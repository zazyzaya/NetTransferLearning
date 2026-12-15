import torch 
from torch import nn 
from torch_geometric.utils import scatter

# NOTE: lines/blocks tagged "AI" below were written by Claude (2026-12-10).
# Untagged lines are unchanged from the original.

class RelGraphEmbedder(nn.Module): 
    def __init__(self, emb_dim, layers=4, device='cpu'):
        super().__init__()

        self.emb_dim = emb_dim
        self.device = device  # Only used to create the parameters; forward() follows g's device
        self.layers = layers  

        # Linear input is 2*emb_dim; it takes cat[x, aggr] like ULTRA
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim * 2, emb_dim, device=device), 
                nn.LayerNorm(emb_dim, device=device),
                nn.ReLU()
            ) for _ in range(layers)
        ])

        # (4, emb_dim) edge-type table per layer instead of one shared
        #     table (ULTRA: `self.relation = nn.Embedding(num_relation, input_dim)`
        #     inside every layer). Kept the original xavier init.
        self.edge_types = nn.ParameterList([
            nn.Parameter(torch.empty((4,emb_dim), device=device))
            for _ in range(layers)
        ])
        for et in self.edge_types:
            nn.init.xavier_uniform_(et)

    def forward(self, g, nid=None):
        '''
        g:       metagraph (edge_index (2,E), edge_type (E,) in 0..3, num_nodes = R)
        nid:     (B,) query relation ids, or a single int. None = all R relations.
        low_mem: never builds the (B,E,d) message tensor (see _aggr_low_mem).
                 Same output up to float error.

        Returns (B, R, d): row b is the full relation table conditioned on
        query relation nid[b].
        '''
        dev = g.edge_index.device           # device comes from g, not self.device
        R = g.num_nodes

        if nid is None:
            nid = torch.arange(R, device=dev)
        nid = torch.as_tensor(nid, device=dev).view(-1)
        B = nid.size(0)

        # Boundary condition: all-ones on the query relation, zeros elsewhere.
        # Same as RelNBFNet.bellmanford in ULTRA (ultra/models.py)
        boundary = torch.zeros((B, R, self.emb_dim), device=dev)
        boundary[torch.arange(B, device=dev), nid] = 1

        src, dst = g.edge_index
        x = boundary.clone()
        for l in range(self.layers):
            edge_types = self.edge_types[l]     # This layer's (4,d) table
            aggr = self._aggr_low_mem(x, src, dst, g.edge_type, edge_types)

            # Re-inject the boundary every layer. ULTRA does this by adding it
            # as one extra self-loop message, which for sum aggregation is just
            # `update + boundary` (ultra/layers.py, message_and_aggregate)
            aggr = aggr + boundary

            # Update from old state and aggregated messages, then the
            # residual / shortcut: `hidden = hidden + layer_input` in ULTRA
            x = self.mlps[l](torch.cat([x, aggr], dim=-1)) + x

        x = x[torch.arange(B), nid] # B x d
        return x 

    # ---- AI optimized ------------------------------------------------------
    def _aggr_low_mem(self, x, src, dst, edge_type, edge_types):
        '''
        Same sum aggregation, without the (B,E,d) intermediate. The message is
        x[src] * w[type], and w only depends on the type, so for each of the 4
        types: sum the neighbours with a sparse matmul first, then scale by w.
        Peak memory is O(B*R*d) instead of O(B*E*d).
        '''
        B, R, d = x.shape
        flat = x.transpose(0, 1).reshape(R, B * d)      # fold batch into features
        out = torch.zeros_like(x)
        for t in range(edge_types.size(0)):
            m = edge_type == t
            if not m.any():
                continue
            A = torch.sparse_coo_tensor(
                torch.stack([dst[m], src[m]]),
                torch.ones(int(m.sum()), device=x.device, dtype=x.dtype),
                (R, R), check_invariants=False
            )
            nb = torch.sparse.mm(A, flat).view(R, B, d).transpose(0, 1)
            out = out + nb * edge_types[t]
        return out
    # ---- AI: end ---------------------------------------------------------
