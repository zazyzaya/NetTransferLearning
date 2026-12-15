'''
***    WARNING   ***
*** AI GENERATED ***

ULTRA-style node encoder: plain relational scatter-gather, few parameters.

Drop-in replacement for NodeAttnEncoder (models/node_embedder.py). Instead of
sampling a node's edges and running a transformer over them, every node starts
from the same learned vector and runs L rounds of ULTRA's
GeneralizedRelationalConv (DistMult message, sum aggregation, layer norm,
residual) over the window graph, with the relation table from
RelGraphEmbedder as the edge "weights":

    msg(u -r-> v)   = x[u] * W_l(rel[r])              (sent to v)
    msg(v <-r- u)   = x[v] * W_l(rel[r + R/2])        (sent to u, inverse rel)
    aggr[v]         = sum of msgs into v  +  x0        (boundary, as in ULTRA)
    x               = x + ReLU(LN(Lin_l([x, aggr])))

W_l is ULTRA's per-layer relation_projection (Linear-ReLU-Linear). All of
these parameters are dataset-agnostic: they only ever see relation
embeddings, never raw features, so they transfer as in ULTRA.

    enc = ScatterNodeEncoder(d, layers=4)
    z = enc(rel_table, data)              # (num_nodes, d), all nodes
    z = enc(rel_table, data, nodes)       # (B, d), only these rows

Continuous edge features (optional, off by default)
--------------------------------------------------
The relation id already carries the edge features in categorical form (the
DBSCAN cluster). To also use the continuous values without unifying feature
spaces across datasets, pass edge_dims={'unsw': F_unsw, 'cic': F_cic, ...}.
Each dataset then gets ONE Linear(F_ds, d) (the only dataset-specific
weights, F_ds * d + d parameters) that maps its own edge_attr into a vector
h_e. Each layer adds a shared Linear(d, d) of h_e to the relation term:

    msg = x[u] * (W_l(rel[r]) + V_l(h_e))

The per-dataset Linear is zero-initialised, so h_e starts at 0 and the model
starts as pure ULTRA. A dataset with no entry in edge_dims (or a call with
dataset=None) skips the term entirely, which is what you get zero-shot on an
unseen dataset. Remember that common.slim() drops edge_attr; add it to
MODEL_ATTRS if you turn this on.

Other notes
-----------
- Unconditional, unlike ULTRA's entity model, which reruns message passing
  from the query head for every query (boundary = rel[q] at h only). That is
  one pass per query edge, far too slow for millions of flows; here one pass
  gives every node's vector.
- Relation table layout is the same as NodeAttnEncoder's 'inverse' mode:
  R rows, base ids 0..R/2-1, inverse ids at + R/2. So the fixed-offset fix
  for build_relgraph (num_base = global max id + 1) is still needed.
- Only nodes that have at least one edge are run. Every edgeless node gets
  the same vector (the result of running the layers with no messages), so
  the cost is O(E * d * L), not O(num_nodes * d * L) on the 1h windows that
  keep all global nodes.
- aggr='sum' is ULTRA's choice and lets the vector encode degree. Given the
  "quiet endpoint" finding on CIC, aggr='mean' is a one-word ablation that
  removes that signal.

Run `python scatter_node_encoder.py` for a CPU self-test on a toy graph.
'''
import torch
from torch import nn
from torch_geometric.utils import scatter


class ScatterNodeEncoder(nn.Module):
    '''
    rel_dim:   width of the relation table (RelGraphEmbedder emb_dim)
    layers:    message passing rounds
    aggr:      'sum' (ULTRA) or 'mean'
    edge_dims: optional {dataset_name: num_edge_features}; see module doc
    '''
    def __init__(self, rel_dim, layers=4, aggr='sum', edge_dims=None):
        super().__init__()
        assert aggr in ('sum', 'mean')
        d = rel_dim
        self.aggr = aggr
        self.out_dim = d
        self.layers = layers

        # Shared initial state for every node (ULTRA uses the query vector at
        # the head and zeros elsewhere; with no query, a learned constant).
        self.init = nn.Parameter(torch.ones(d))

        # ULTRA GeneralizedRelationalConv(project_relations=True)
        self.rel_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
            for _ in range(layers)
        ])
        self.update = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

        # Optional continuous edge features
        self.edge_in = nn.ModuleDict()
        self.edge_mix = None
        if edge_dims:
            for name, f in edge_dims.items():
                lin = nn.Linear(f, d)
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
                self.edge_in[name] = lin
            self.edge_mix = nn.ModuleList([nn.Linear(d, d, bias=False)
                                           for _ in range(layers)])

    def _layer(self, l, x, x0, src, dst, rel_ids, rel_emb, h_e, n):
        r = self.rel_proj[l](rel_emb)[rel_ids]            # (2E, d)
        if h_e is not None:
            r = r + self.edge_mix[l](h_e)
        msg = x[src] * r                                  # DistMult
        aggr = scatter(msg, dst, dim=0, dim_size=n, reduce=self.aggr)
        aggr = aggr + x0                                  # boundary self-loop
        return x + torch.relu(self.norm[l](self.update[l](torch.cat([x, aggr], -1))))

    def forward(self, rel_emb, data, nodes=None, edge_rel=None,
                dataset=None, edge_attr=None):
        '''
        rel_emb:   (R, d) relation table, R = 2 * num_base (inverse at + R/2)
        data:      Data with edge_index (2,E), num_nodes, edge_type (E,)
        nodes:     (B,) node ids to return; None = all data.num_nodes
        edge_rel:  (E,) relation ids if not on data.edge_type
        dataset:   key into edge_dims; None = don't use edge features
        edge_attr: (E, F) if not on data.edge_attr (only read when dataset
                   has an entry in edge_dims)
        Returns (B, d) or (num_nodes, d)
        '''
        ei = data.edge_index
        dev = ei.device
        rel = data.edge_type if edge_rel is None else edge_rel
        rel = rel.view(-1).long()
        N = int(data.num_nodes)
        R = rel_emb.size(0)
        n_base = R // 2
        if rel.numel() and int(rel.max()) >= n_base:
            raise IndexError(
                'Graph has relation id %d but rel_emb has %d rows (base ids '
                '0..%d, inverse ids at +%d).' % (int(rel.max()), R, n_base - 1, n_base))

        # Edge features -> h_e (E, d), or None
        h_e = None
        if dataset is not None and dataset in self.edge_in:
            ea = data.edge_attr if edge_attr is None else edge_attr
            h_e = self.edge_in[dataset](ea.to(rel_emb.dtype))
            h_e = torch.cat([h_e, h_e])                   # same for inverse

        # Compact to nodes that have edges; slot `n_act` is a shared
        # stand-in for every edgeless node.
        act, local = ei.reshape(-1).unique(return_inverse=True)
        n_act = act.numel()
        local = local.view(2, -1)
        src = torch.cat([local[0], local[1]])
        dst = torch.cat([local[1], local[0]])
        rel_ids = torch.cat([rel, rel + n_base])

        n = n_act + 1
        x0 = self.init.to(rel_emb.dtype).expand(n, -1)
        x = x0
        for l in range(self.layers):
            x = self._layer(l, x, x0, src, dst, rel_ids, rel_emb, h_e, n)

        # Map global ids -> rows of x
        row = torch.full((N,), n_act, dtype=torch.long, device=dev)
        row[act] = torch.arange(n_act, device=dev)
        if nodes is None:
            return x[row]
        nodes = torch.as_tensor(nodes, device=dev).view(-1).long()
        if nodes.numel() and (int(nodes.min()) < 0 or int(nodes.max()) >= N):
            raise IndexError('node id out of range [0, %d)' % N)
        return x[row[nodes]]


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    from torch_geometric.data import Data
    torch.manual_seed(0)

    N, E, n_base, d = 50, 300, 6, 16
    ei = torch.randint(0, 40, (2, E))          # nodes 40..49 have no edges
    data = Data(edge_index=ei, num_nodes=N,
                edge_type=torch.randint(0, n_base, (E,)),
                edge_attr=torch.randn(E, 7))
    rel_emb = torch.randn(2 * n_base, d)

    enc = ScatterNodeEncoder(d, layers=4, edge_dims={'toy': 7, 'other': 11})
    z_all = enc(rel_emb, data)
    assert z_all.shape == (N, d) and torch.isfinite(z_all).all()

    # Subset matches the full pass
    nodes = torch.tensor([0, 5, 45, 49, 3])
    assert torch.allclose(enc(rel_emb, data, nodes), z_all[nodes])

    # Edgeless nodes share one vector
    assert torch.allclose(z_all[40], z_all[49])

    # Compaction gives the same answer as running on all N nodes
    def naive(enc, rel_emb, data):
        src = torch.cat([data.edge_index[0], data.edge_index[1]])
        dst = torch.cat([data.edge_index[1], data.edge_index[0]])
        rid = torch.cat([data.edge_type, data.edge_type + n_base])
        x0 = enc.init.expand(N, -1); x = x0
        for l in range(enc.layers):
            x = enc._layer(l, x, x0, src, dst, rid, rel_emb, None, N)
        return x
    assert torch.allclose(naive(enc, rel_emb, data), z_all, atol=1e-6)

    # Zero-init edge projection: features are a no-op at start
    assert torch.allclose(enc(rel_emb, data, dataset='toy'), z_all, atol=1e-6)
    # ...and get gradients so they can learn
    enc(rel_emb, data, dataset='toy').sum().backward()
    assert enc.edge_in['toy'].weight.grad.abs().sum() > 0
    assert enc.edge_in['other'].weight.grad is None

    # Bad relation id is caught
    try:
        enc(rel_emb[:2 * (n_base - 1)], data); raise AssertionError
    except IndexError:
        pass

    shared = sum(p.numel() for k, p in enc.named_parameters() if not k.startswith('edge_in'))
    plain = sum(p.numel() for p in ScatterNodeEncoder(32, 4).parameters())
    print('ok | d=16: %d shared params (+%d per-dataset) | d=32, L=4, no edge feats: %d params'
          % (shared, d * 7 + d, plain))
