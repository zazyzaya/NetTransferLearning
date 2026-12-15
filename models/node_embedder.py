'''
***    WARNING   ***
*** AI GENERATED ***

Inductive node encoder on top of the ULTRA-style relation table.

A node (IP) has no learned embedding of its own. It is described only by the
relation embeddings of the flows that touch it, optionally restricted to a
time window before a query time, pooled by a small transformer.

Usage. `data` is the torch_geometric Data from preprocess_data.py
(edge_index, ts, ts_end, num_nodes, ...). The only thing it lacks is the
relation id of every edge, so either set it as an attribute or pass it:

    data.edge_type = edge_rel                   # (E,) long, DBSCAN id + 1
    enc = NodeAttnEncoder(rel_dim=d)
    z = enc(rel_table, data, nodes, t=query_times, window=W)    # (B, out_dim)

    # or, without touching data:
    z = enc(rel_table, data, nodes, t=query_times, window=W, edge_rel=edge_rel)

Two pieces:

  NodeAttnEncoder     nn.Module. For a batch of nodes: look up (and cap) their
                      out- and in-edges, turn each edge into its relation
                      embedding, run self-attention over the joint list with a
                      [CLS] token, and return the [CLS] state. (B, out_dim)

  NodeEdgeIndex       Helper the encoder builds from `data` on first use and
                      caches. NOT a V x V matrix: it is the edge list sorted by
                      (node, time) plus a (V+1,) pointer array, once for
                      out-edges and once for in-edges (CSR layout), so memory
                      is O(E + V). It lets the edges of a batch of nodes in a
                      time window be found by a batched binary search instead
                      of scanning all E edges. It is rebuilt automatically if
                      data's tensors are replaced (e.g. after data.to(device)).

Design choices (all switchable, see NodeAttnEncoder.__init__):

  Direction     Default 'inverse': an out-edge v -r-> u is the token rel_emb[r]
                and an in-edge u -r-> v is the token rel_emb[r + R/2], i.e. the
                inverse relation that build_metagraph already creates at offset
                max+1. So a node is always described by relations it is the
                HEAD of, as in ULTRA. 'marker' instead uses rel_emb[r] for both
                and adds a learned in/out vector (use this if the table has no
                inverse rows).

  High degree   At most `max_neighbors` edges are used PER DIRECTION, so a
                node with millions of in-flows cannot crowd out its out-flows.
                Default sampling is 'uniform': stratified over the node's
                time-sorted edges in the window (one draw per equal-count
                stratum; random while training, stratum midpoints in eval, so
                eval is deterministic). 'recent' takes the last K before the
                query time instead. Because capping hides the true degree,
                log1p(#out), log1p(#in) in the window are fed to the [CLS]
                token (use_degree=True).

  Variable      Padding + key-padding mask. The batch is trimmed to the
  degree        largest neighbour count actually present. Nodes with no edges
                in the window still get a finite vector ([CLS] attends to
                itself only).

  Leakage       With a query time t, only edges with time < t are used (strict;
                inclusive=True makes it <=). Edge time is data.ts_end, not
                ts (time_attr='ts_end'): a flow's relation id comes from whole-flow features
                (bytes, duration, ...), so a flow that started before t but is
                still running at t is not observable yet. With t=None every
                edge is used, INCLUDING the flow you may be classifying; pass
                exclude_eid to drop it.

  edge_attr     Not used. Tokens are relation embeddings only (plus an optional
                encoding of how long before t the flow ended, use_time=True).

Memory is O(B * (2K+1) * d) for activations and O(B * heads * (2K+1)^2) for
attention weights, independent of node degree.

Run `python node_attn_encoder.py` for the self-test on a toy graph.
'''
import math

import torch
from torch import nn


def _bisect_left(sorted_vals, lo, hi, x):
    '''
    Batched bisect_left. For each b, the first position p in [lo[b], hi[b])
    with sorted_vals[p] >= x[b] (hi[b] if none). sorted_vals only has to be
    sorted inside each [lo[b], hi[b]) slice.
    '''
    lo, hi = lo.clone(), hi.clone()
    last = sorted_vals.numel() - 1
    if last < 0:
        return lo
    n_iter = int((hi - lo).max().item()).bit_length() if lo.numel() else 0
    for _ in range(n_iter):
        active = lo < hi
        mid = (lo + hi) // 2
        go_right = sorted_vals[mid.clamp(max=last)] < x
        lo = torch.where(active & go_right, mid + 1, lo)
        hi = torch.where(active & ~go_right, mid, hi)
    return lo


def _bisect_right(sorted_vals, lo, hi, x):
    '''Same, but the first position with sorted_vals[p] > x[b].'''
    lo, hi = lo.clone(), hi.clone()
    last = sorted_vals.numel() - 1
    if last < 0:
        return lo
    n_iter = int((hi - lo).max().item()).bit_length() if lo.numel() else 0
    for _ in range(n_iter):
        active = lo < hi
        mid = (lo + hi) // 2
        go_right = sorted_vals[mid.clamp(max=last)] <= x
        lo = torch.where(active & go_right, mid + 1, lo)
        hi = torch.where(active & ~go_right, mid, hi)
    return lo


class NodeEdgeIndex:
    '''
    Per-node, time-sorted edge lists. Build once per graph and reuse.

    edge_index: (2, E) long
    edge_rel:   (E,) long, BASE relation id of every edge in 0..R/2-1 (the
                DBSCAN id after the +1 shift, without the inverse offset)
    t:          (E,) edge times, or None for a static graph. Use data.ts_end
                (see "Leakage" in the module docstring). Keep it float64 or
                int64: millisecond epoch times do not fit in float32.
    num_nodes:  defaults to edge_index.max() + 1

    Holds 2 extra long tensors and (if t is given) 2 time tensors of size E,
    on the same device as edge_index. Move with .to(device).
    '''
    def __init__(self, edge_index, edge_rel, t=None, num_nodes=None):
        assert edge_index.dim() == 2 and edge_index.size(0) == 2
        E = edge_index.size(1)
        assert edge_rel.shape == (E,)
        assert t is None or t.shape == (E,)
        if num_nodes is None:
            num_nodes = int(edge_index.max()) + 1 if E else 0

        # [range checks 2026-12-15] On a GPU an out-of-range index is only
        # reported later, at some unrelated line, as "device-side assert
        # triggered". Check here and say what is wrong instead.
        num_nodes = int(num_nodes)
        self.max_rel = int(edge_rel.max()) if E else -1
        if E:
            if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
                raise ValueError(
                    'edge_index has node ids in [%d, %d] but num_nodes is %d'
                    % (int(edge_index.min()), int(edge_index.max()), num_nodes))
            if int(edge_rel.min()) < 0:
                raise ValueError(
                    'Relation ids must be >= 0 but the smallest is %d. Did the '
                    'DBSCAN noise label (-1) miss its +1 shift?' % int(edge_rel.min()))

        self.num_nodes = num_nodes
        self.num_edges = E
        self.src, self.dst = edge_index[0], edge_index[1]
        self.edge_rel = edge_rel
        self.t = t

        # Sort edges by (node, time): stable sort by time, then by node
        by_time = torch.argsort(t, stable=True) if t is not None else None
        self.ptr, self.eid, self.time = {}, {}, {}
        for name, node in (('out', self.src), ('in', self.dst)):
            if by_time is None:
                perm = torch.argsort(node, stable=True)
            else:
                perm = by_time[torch.argsort(node[by_time], stable=True)]
            deg = torch.bincount(node, minlength=num_nodes)
            ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=node.device)
            ptr[1:] = torch.cumsum(deg, 0)
            self.ptr[name] = ptr
            self.eid[name] = perm
            self.time[name] = t[perm] if t is not None else None

    @classmethod
    def from_data(cls, data, edge_rel=None, time_attr='ts_end', rel_attr='edge_type'):
        '''
        Build from a torch_geometric Data (edge_index, ts / ts_end, num_nodes).
        Relation ids come from `edge_rel` if given, else from data[rel_attr].
        time_attr=None, or a Data without that attribute, gives a static index.
        '''
        if edge_rel is None:
            edge_rel = getattr(data, rel_attr, None)
            if edge_rel is None:
                raise ValueError(
                    'No relation ids: set data.%s to the (E,) base relation id '
                    'of every edge, or pass edge_rel=' % rel_attr)
        t = getattr(data, time_attr, None) if time_attr else None
        edge_rel = edge_rel.to(data.edge_index.device)
        idx = cls(data.edge_index, edge_rel, t, num_nodes=data.num_nodes)
        return idx

    def to(self, device):
        for k in ('src', 'dst', 'edge_rel', 't'):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v.to(device))
        for d in (self.ptr, self.eid, self.time):
            for k, v in d.items():
                if v is not None:
                    d[k] = v.to(device)
        return self

    @property
    def device(self):
        return self.src.device

    def _as_time(self, x, B):
        '''Scalar or (B,) -> (B,) tensor in the dtype of the stored times.'''
        x = torch.as_tensor(x, device=self.device)
        if not self.t.dtype.is_floating_point and x.dtype.is_floating_point:
            raise TypeError('Edge times are integer; pass integer query times / window.')
        return x.to(self.t.dtype).expand(B)

    def ranges(self, direction, nodes, t=None, window=None, inclusive=False):
        '''
        Positions [lo, hi) into self.eid[direction] holding the edges of each
        node with   t - window <= time < t   (<= t if inclusive).
        t=None: all edges. window=None: everything before t.
        '''
        ptr = self.ptr[direction]
        lo, hi = ptr[nodes], ptr[nodes + 1]
        if t is None:
            if window is not None:
                raise ValueError('window needs query times t')
            return lo, hi
        if self.t is None:
            raise ValueError('This graph has no edge times')

        times = self.time[direction]
        B = nodes.numel()
        t = self._as_time(t, B)
        upper = (_bisect_right if inclusive else _bisect_left)(times, lo, hi, t)
        if window is not None:
            lo = _bisect_left(times, lo, upper, t - self._as_time(window, B))
        return lo, upper


class NodeAttnEncoder(nn.Module):
    '''
    rel_dim:        width of the relation table handed to forward()
    d_model:        transformer width (default rel_dim)
    out_dim:        output width (default d_model)
    heads, layers:  transformer size
    max_neighbors:  cap on edges used per node PER DIRECTION
    sample:         'uniform' (stratified over time) or 'recent' (last K)
    direction:      'inverse' (in-edges use rel id + R/2) or 'marker'
                    (same rel id, plus a learned in/out vector)
    use_degree:     feed log1p(in/out edge counts in the window) to [CLS]
    use_time:       add an encoding of (t - edge time) to each token. Only
                    applied when forward() gets t.
    time_attr:      which Data attribute is the edge time ('ts_end' or 'ts')
    rel_attr:       which Data attribute holds the (E,) base relation ids,
                    used when forward() is not given edge_rel
    '''
    def __init__(self, rel_dim, d_model=None, out_dim=None, heads=4, layers=1,
                 max_neighbors=32, sample='uniform', direction='inverse',
                 use_degree=True, use_time=False, dropout=0.0,
                 time_attr='ts_end', rel_attr='edge_type'):
        super().__init__()
        assert sample in ('uniform', 'recent')
        assert direction in ('inverse', 'marker')
        d_model = d_model or rel_dim
        out_dim = out_dim or d_model

        self.max_neighbors = max_neighbors
        self.sample = sample
        self.direction = direction
        self.d_model = d_model
        self.out_dim = out_dim      # [2026-12-15] Isaiah's addition, kept
        self.time_attr = time_attr
        self.rel_attr = rel_attr
        self._cache = None      # (edge_index, edge_rel, time, NodeEdgeIndex)

        self.in_proj = nn.Identity() if rel_dim == d_model else nn.Linear(rel_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.cls, std=0.02)

        self.dir_emb = nn.Embedding(2, d_model) if direction == 'marker' else None
        self.deg_proj = nn.Linear(2, d_model) if use_degree else None
        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        ) if use_time else None

        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
            batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))

    # ------------------------------------------------------------------
    def index(self, data, edge_rel=None):
        '''
        The NodeEdgeIndex for `data`. Built on first use and reused for as
        long as data.edge_index, the relation ids and the time tensor are the
        same tensor objects. `data` may also be a ready-made NodeEdgeIndex.
        '''
        if isinstance(data, NodeEdgeIndex):
            return data
        rel = edge_rel if edge_rel is not None else getattr(data, self.rel_attr, None)
        t = getattr(data, self.time_attr, None) if self.time_attr else None
        c = self._cache
        if c is not None and c[0] is data.edge_index and c[1] is rel and c[2] is t:
            return c[3]
        idx = NodeEdgeIndex.from_data(data, edge_rel, self.time_attr, self.rel_attr)
        self._cache = (data.edge_index, rel, t, idx)
        return idx

    def _pick(self, lo, hi):
        '''
        Choose up to K positions from every [lo, hi). Returns pos (B,K') and
        valid (B,K'), with K' = min(K, largest count in the batch).
        '''
        cnt = hi - lo
        K = min(self.max_neighbors, int(cnt.max().item()) if cnt.numel() else 0)
        ar = torch.arange(K, device=lo.device)
        valid = ar[None, :] < cnt[:, None]

        if self.sample == 'recent':
            pos = hi[:, None] - 1 - ar[None, :]
        else:
            # Not capped: take everything, in time order
            pos = lo[:, None] + ar[None, :]
            # Capped: split the count into K equal strata, one draw from each.
            # Strata are disjoint, so there are no repeats.
            big = cnt > K
            if big.any():
                c = cnt[big][:, None]
                start = (ar[None, :] * c) // K              # integer stratum bounds
                width = ((ar[None, :] + 1) * c) // K - start    # >= 1 because c > K
                if self.training:
                    u = torch.rand(start.shape, device=lo.device, dtype=torch.double)
                else:
                    u = 0.5
                off = torch.floor(u * width.double()).long()
                off = torch.minimum(off, width - 1)
                pos[big] = lo[big][:, None] + start + off

        return pos.clamp(min=0), valid

    def gather(self, data, nodes, t=None, window=None, exclude_eid=None,
               inclusive=False, edge_rel=None):
        '''
        Look up the (capped) edge lists of a batch of nodes.

        Returns a dict of
          eid    (B, L) edge ids, out-edges first then in-edges (0 where padded)
          is_in  (B, L) True for in-edge slots
          valid  (B, L) False for padding / excluded edges
          count  (B, 2) number of [out, in] edges in the window BEFORE capping
        '''
        adj = self.index(data, edge_rel)
        nodes = torch.as_tensor(nodes, device=adj.device).view(-1)
        B = nodes.numel()
        # [range checks 2026-12-15]
        if B and (int(nodes.min()) < 0 or int(nodes.max()) >= adj.num_nodes):
            raise IndexError(
                'nodes has ids in [%d, %d] but the graph has %d nodes'
                % (int(nodes.min()), int(nodes.max()), adj.num_nodes))
        if exclude_eid is not None:
            exclude_eid = torch.as_tensor(exclude_eid, device=adj.device).view(-1)

        eids, valids, counts, is_in = [], [], [], []
        for d, name in enumerate(('out', 'in')):
            lo, hi = adj.ranges(name, nodes, t, window, inclusive)
            pos, valid = self._pick(lo, hi)
            if adj.num_edges:
                eid = adj.eid[name][pos.clamp(max=adj.num_edges - 1)]
            else:
                eid = pos
            cnt = hi - lo

            if exclude_eid is not None:
                valid = valid & (eid != exclude_eid[:, None])
                # Was the excluded edge one of this node's edges in the window?
                # If so it should not count towards the degree either.
                own = (adj.src if name == 'out' else adj.dst)[exclude_eid] == nodes
                p = adj.ptr[name]
                full = (lo == p[nodes]) & (hi == p[nodes + 1])
                if t is not None:
                    te = adj.t[exclude_eid]
                    tq = adj._as_time(t, B)
                    inside = (te <= tq) if inclusive else (te < tq)
                    if window is not None:
                        inside &= te >= tq - adj._as_time(window, B)
                else:
                    inside = full
                cnt = cnt - (own & inside).long()

            eids.append(torch.where(valid, eid, torch.zeros_like(eid)))
            valids.append(valid)
            counts.append(cnt)
            is_in.append(torch.full_like(valid, bool(d)))

        return dict(
            eid=torch.cat(eids, 1), is_in=torch.cat(is_in, 1),
            valid=torch.cat(valids, 1), count=torch.stack(counts, 1)
        )

    # ------------------------------------------------------------------
    def forward(self, rel_emb, data, nodes, t=None, window=None,
                exclude_eid=None, inclusive=False, edge_rel=None):
        '''
        rel_emb:     (R, rel_dim) relation table, e.g. RelGraphEmbedder's
                     x[arange(R), arange(R)]. With direction='inverse' R must
                     be 2 * (number of base relations).
        data:        torch_geometric Data with edge_index (2,E), num_nodes,
                     ts_end (E,) and the relation ids as data.edge_type
        edge_rel:    (E,) base relation ids, if they are not on data. Pass the
                     same tensor object every call so the index is reused.
        nodes:       (B,) node ids
        t:           (B,) or scalar query times, same units and dtype kind as
                     data.ts_end (int64 ms). None = use all edges.
        window:      scalar or (B,) window length; edges in [t - window, t).
                     None = everything before t.
        exclude_eid: (B,) edge id to hide from node b (e.g. the flow being
                     classified, when t is None)
        inclusive:   allow edges with time == t

        Returns (B, out_dim)
        '''
        adj = self.index(data, edge_rel)
        g = self.gather(adj, nodes, t, window, exclude_eid, inclusive)
        eid, is_in, valid, count = g['eid'], g['is_in'], g['valid'], g['count']
        B, L = eid.shape

        if adj.num_edges:
            rel = adj.edge_rel[eid]
        else:
            rel = eid
        # [range checks 2026-12-15] the relation table must have a row for
        # every relation id in this graph
        R = rel_emb.size(0)
        n_base = R // 2 if self.direction == 'inverse' else R
        if adj.max_rel >= n_base:
            raise IndexError(
                'The graph has relation id %d, but rel_emb has %d rows, which '
                'leaves room for base relation ids 0..%d%s.'
                % (adj.max_rel, R, n_base - 1,
                   ' (first half base, second half inverse)'
                   if self.direction == 'inverse' else ''))
        if self.direction == 'inverse':
            rel = rel + is_in.long() * n_base

        tok = self.in_proj(rel_emb[rel])                        # (B,L,d)
        if self.dir_emb is not None:
            tok = tok + self.dir_emb(is_in.long())
        if self.time_proj is not None and t is not None and L:
            dt = (adj._as_time(t, B)[:, None] - adj.t[eid]).clamp(min=0)
            dt = torch.log1p(dt.to(tok.dtype)).masked_fill(~valid, 0)
            tok = tok + self.time_proj(dt[..., None])

        cls = self.cls.expand(B, -1)
        if self.deg_proj is not None:
            cls = cls + self.deg_proj(torch.log1p(count.to(tok.dtype)))

        if B == 0:      # [2026-12-15] empty batch: the transformer cannot take it
            return tok.new_zeros((0, self.out_dim))

        x = torch.cat([cls[:, None], tok], dim=1)               # (B,1+L,d)
        # True = ignore. [CLS] is never masked, so no row is fully masked
        pad = torch.cat([valid.new_zeros(B, 1), ~valid], dim=1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.out(x[:, 0])


# ----------------------------------------------------------------------
# Self-test on a toy graph
# ----------------------------------------------------------------------
def _self_test():
    torch.manual_seed(0)
    N, E, n_base, d = 30, 600, 5, 16
    R = 2 * n_base

    ei = torch.randint(0, N - 2, (2, E))        # nodes N-2, N-1 have no edges
    ei[:, :200] = torch.tensor([[0], [1]])      # node 0: 200+ out, node 1: 200+ in
    rel = torch.randint(0, n_base, (E,))
    ts = torch.randint(0, 1000, (E,)).double() + 1.7e12     # ms-epoch sized
    adj = NodeEdgeIndex(ei, rel, ts, num_nodes=N)

    def brute(node, t=None, window=None, inclusive=False):
        keep = torch.ones(E, dtype=torch.bool)
        if t is not None:
            keep &= (ts <= t) if inclusive else (ts < t)
            if window is not None:
                keep &= ts >= t - window
        out = set(torch.nonzero(keep & (ei[0] == node)).view(-1).tolist())
        inn = set(torch.nonzero(keep & (ei[1] == node)).view(-1).tolist())
        return out, inn

    nodes = torch.arange(N)
    tq = torch.randint(0, 1000, (N,)).double() + 1.7e12

    # 1) Lookup is exact when nothing is capped
    big = NodeAttnEncoder(d, max_neighbors=10_000)
    for sample in ('uniform', 'recent'):
        big.sample = sample
        for t, w, inc in ((None, None, False), (tq, None, False),
                          (tq, 100.0, False), (tq, 100.0, True)):
            g = big.gather(adj, nodes, t, w, inclusive=inc)
            for b in range(N):
                o, i = brute(b, None if t is None else t[b].item(), w, inc)
                v = g['valid'][b]
                got_o = g['eid'][b][v & ~g['is_in'][b]].tolist()
                got_i = g['eid'][b][v & g['is_in'][b]].tolist()
                assert sorted(got_o) == sorted(o) and sorted(got_i) == sorted(i)
                assert g['count'][b].tolist() == [len(o), len(i)]
                if t is not None and not inc:       # nothing from the future
                    assert (ts[g['eid'][b][v]] < t[b]).all()
    print('ok  lookup matches brute force (all / before t / window / inclusive)')

    # 2) Capping: no repeats, only legal edges, true count is kept
    for sample in ('uniform', 'recent'):
        for train in (True, False):
            enc = NodeAttnEncoder(d, max_neighbors=8, sample=sample).train(train)
            g = enc.gather(adj, nodes, tq, 500.0)
            assert g['eid'].shape[1] <= 16
            for b in range(N):
                o, i = brute(b, tq[b].item(), 500.0)
                v = g['valid'][b]
                got = g['eid'][b][v].tolist()
                got_o = g['eid'][b][v & ~g['is_in'][b]].tolist()
                got_i = g['eid'][b][v & g['is_in'][b]].tolist()
                assert len(set(got_o)) == len(got_o) and len(set(got_i)) == len(got_i)
                assert set(got_o) <= o and set(got_i) <= i
                assert len(got_o) == min(8, len(o)) and len(got_i) == min(8, len(i))
                assert g['count'][b].tolist() == [len(o), len(i)]
            if sample == 'recent':      # really the latest ones
                o, _ = brute(0, tq[0].item(), 500.0)
                v = g['valid'][0] & ~g['is_in'][0]
                kth = sorted(ts[list(o)].tolist())[-int(v.sum())]
                assert (ts[g['eid'][0][v]] >= kth).all()
    print('ok  capping (uniform + recent): subset, no repeats, counts kept')

    # 3) Shapes, isolated nodes, eval determinism
    table = nn.Parameter(torch.randn(R, d))
    enc = NodeAttnEncoder(d, out_dim=24, max_neighbors=8, use_time=True)
    out = enc(table, adj, nodes, tq, 200.0)
    assert out.shape == (N, 24) and torch.isfinite(out).all()
    enc.eval()
    a, b = enc(table, adj, nodes, tq, 200.0), enc(table, adj, nodes, tq, 200.0)
    assert torch.equal(a, b)
    out_all = enc(table, adj, nodes)                # no time at all
    assert out_all.shape == (N, 24) and torch.isfinite(out_all).all()
    assert torch.allclose(out_all[-1], out_all[-2])         # both edgeless
    early = enc(table, adj, nodes, ts.min(), None)          # nothing before t
    assert torch.allclose(early, out_all[-1].expand(N, -1), atol=1e-6)
    print('ok  shapes, edgeless nodes finite, eval deterministic')

    # 4) Padding really is masked: junk relation rows in padded slots and a
    #    different batch composition (hence different padding) change nothing
    enc = NodeAttnEncoder(d, max_neighbors=10_000).eval()
    full = enc(table, adj, nodes, tq, 300.0)
    alone = torch.cat([enc(table, adj, nodes[b:b + 1], tq[b:b + 1], 300.0) for b in range(N)])
    assert torch.allclose(full, alone, atol=1e-5)
    print('ok  padding masked (batched == one node at a time)')

    # 5) Future edges cannot influence the output
    rel2, ts2 = rel.clone(), ts
    t0 = torch.full((N,), 500.0).double() + 1.7e12
    future = ts >= t0[0]
    rel2[future] = torch.randint(0, n_base, (int(future.sum()),))
    adj2 = NodeEdgeIndex(ei, rel2, ts2, num_nodes=N)
    assert (rel2 != rel).any()
    assert torch.allclose(enc(table, adj, nodes, t0), enc(table, adj2, nodes, t0), atol=1e-6)
    assert not torch.allclose(enc(table, adj, nodes), enc(table, adj2, nodes), atol=1e-6)
    print('ok  changing edges at/after t leaves the output unchanged')

    # 6) exclude_eid
    ex = torch.arange(N - 2)                    # edge b for node ei[0, b]
    ex_nodes = ei[0, ex]
    g = enc.gather(adj, ex_nodes, exclude_eid=ex)
    g0 = enc.gather(adj, ex_nodes)
    assert not ((g['eid'] == ex[:, None]) & g['valid']).any()
    self_loop = ei[0, ex] == ei[1, ex]
    assert torch.equal(g0['count'][:, 0] - g['count'][:, 0], torch.ones_like(ex))
    assert torch.equal(g0['count'][:, 1] - g['count'][:, 1], self_loop.long())
    print('ok  exclude_eid hides the edge and fixes the count')

    # 7) Gradients reach the relation table, through both directions
    for direction in ('inverse', 'marker'):
        enc = NodeAttnEncoder(d, max_neighbors=8, direction=direction)
        tab = nn.Parameter(torch.randn(R, d))
        derived = torch.tanh(tab) * 2           # stands in for RelGraphEmbedder
        enc(derived, adj, nodes, tq, 500.0).sum().backward()
        rows = tab.grad.abs().sum(1) > 0
        if direction == 'inverse':
            assert rows.all()                   # base and inverse rows
        else:
            assert rows[:n_base].all() and not rows[n_base:].any()
        assert all(p.grad is not None for p in enc.parameters())
    print('ok  gradients flow into the relation table')

    # 8) Static graph (no times) and integer times
    adj_s = NodeEdgeIndex(ei, rel, None, num_nodes=N)
    assert enc(table, adj_s, nodes).shape == (N, d)
    try:
        enc(table, adj_s, nodes, tq)
        raise AssertionError('expected an error')
    except ValueError:
        pass
    adj_i = NodeEdgeIndex(ei, rel, ts.long(), num_nodes=N)
    enc.eval()
    a = enc(table, adj_i, nodes, tq.long(), 500)
    b = enc(table, adj, nodes, tq, 500.0)
    assert torch.allclose(a, b, atol=1e-6)
    print('ok  static graph and integer timestamps')

    # 9) A hub with 2M flows costs the same as any other node
    E_big = 2_000_000
    ei_b = torch.stack([torch.zeros(E_big, dtype=torch.long), torch.randint(1, 1000, (E_big,))])
    adj_b = NodeEdgeIndex(ei_b, torch.randint(0, n_base, (E_big,)), torch.rand(E_big).double())
    enc = NodeAttnEncoder(d, max_neighbors=32)
    g = enc.gather(adj_b, torch.tensor([0, 1]), torch.tensor([0.9, 0.9]), 0.5)
    assert g['eid'].shape == (2, 64) and g['count'][0, 0] > 900_000
    tsel = adj_b.t[g['eid'][0][g['valid'][0]]]
    assert (tsel < 0.9).all() and (tsel >= 0.4).all()
    assert enc(table, adj_b, torch.tensor([0, 1]), 0.9, 0.5).shape == (2, d)
    print('ok  2M-edge hub: %d edges in window, %d used' % (g['count'][0, 0], g['valid'][0].sum()))

    # 10) The real interface: a torch_geometric Data shaped like preprocess_data's
    try:
        from torch_geometric.data import Data
    except ImportError:
        print('--  torch_geometric not installed, Data test skipped')
    else:
        ts_i = ts.long()
        data = Data(edge_index=ei, ts=ts_i - 5, ts_end=ts_i,
                    edge_attr=torch.randn(E, 7), y=torch.zeros(E, dtype=torch.long),
                    num_nodes=N)
        enc = NodeAttnEncoder(d, max_neighbors=8).eval()
        ref = enc(table, NodeEdgeIndex(ei, rel, ts_i, num_nodes=N), nodes, tq.long(), 500)
        try:
            enc(table, data, nodes, tq.long(), 500)
            raise AssertionError('expected an error')
        except ValueError:
            pass                                    # no relation ids yet
        a = enc(table, data, nodes, tq.long(), 500, edge_rel=rel)
        idx = enc._cache[3]
        enc(table, data, nodes, tq.long(), 500, edge_rel=rel)
        assert enc._cache[3] is idx                 # reused, not rebuilt
        data.edge_type = rel
        b = enc(table, data, nodes, tq.long(), 500)
        assert torch.allclose(a, ref) and torch.allclose(b, ref)
        assert idx.ptr['out'].shape == (N + 1,) and idx.eid['out'].shape == (E,)
        data2 = data.clone()                        # new tensors -> rebuilt
        enc(table, data2, nodes, tq.long(), 500)
        assert enc._cache[3] is not idx
        enc_ts = NodeAttnEncoder(d, max_neighbors=8, time_attr='ts').eval()
        enc_ts.load_state_dict(enc.state_dict())
        assert not torch.allclose(enc_ts(table, data, nodes, tq.long(), 500), ref)
        print('ok  takes a torch_geometric Data directly (edge_type attr or edge_rel=)')

    # 11) Out-of-range inputs give a readable error instead of a bad index
    enc = NodeAttnEncoder(d)
    for bad in (lambda: NodeEdgeIndex(ei, rel - 1, ts, num_nodes=N),        # -1 = unshifted noise
                lambda: NodeEdgeIndex(ei, rel, ts, num_nodes=N - 5),        # node id too big
                lambda: enc(table, adj, torch.tensor([N])),                 # unknown node
                lambda: enc(table[:R - 2], adj, nodes)):                    # table too small
        try:
            bad()
            raise AssertionError('expected an error')
        except (ValueError, IndexError):
            pass
    print('ok  out-of-range node / relation ids raise clear errors')

    # 12) No-neighbour cases: a graph where nearly every node is isolated
    #     (like one hour cut out of a big graph), one with no out- or
    #     in-edges for the whole batch, and an empty batch
    sub = NodeEdgeIndex(ei[:, :3], rel[:3], ts[:3], num_nodes=10_000)
    out = enc(table, sub, torch.arange(10_000))
    assert out.shape == (10_000, d) and torch.isfinite(out).all()
    out = enc(table, sub, torch.tensor([1, 5, 9_999]))      # node 1 only has in-edges
    assert out.shape == (3, d) and torch.isfinite(out).all()
    out = enc(table, sub, torch.tensor([5, 9_999]), ts[:2], 10.0)
    assert out.shape == (2, d) and torch.isfinite(out).all()
    out.sum().backward()
    assert enc(table, sub, torch.empty(0, dtype=torch.long)).shape == (0, d)
    print('ok  isolated nodes, empty directions and empty batch')

    print('All tests passed.')


if __name__ == '__main__':
    _self_test()
