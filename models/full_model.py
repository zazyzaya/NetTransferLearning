import torch
from torch import nn

from models.rel_graph_embedder import RelGraphEmbedder
from models.scatter_node_encoder import ScatterNodeEncoder     # AI: was NodeAttnEncoder
from to_relation_graph import build_relgraph

# NOTE: lines/blocks tagged "AI" were written by Claude (2026-12-11, cleaned
# up 2026-12-15 for ScatterNodeEncoder). Untagged lines are unchanged.

class Embedder(nn.Module):
    def __init__(self, rel_size, rel_layers, node_layers, node_kwargs=dict(), rel_kwargs=dict(), device='cpu', window=60*60,
                 edge_chunk=1_000_000):  # AI: edges per classifier call (no-grad only)
        super().__init__()

        self.rel = RelGraphEmbedder(rel_size, layers=rel_layers, device=device, **rel_kwargs)
        self.node = ScatterNodeEncoder(rel_size, layers=node_layers, **node_kwargs).to(device)    # AI
        self.cls = nn.Linear(self.node.out_dim*2 + rel_size, 1, device=device)
        self.loss = nn.BCEWithLogitsLoss()

        self.window = window
        self.device = device
        self.edge_chunk = edge_chunk    # AI

    def encode(self, g):
        rel_graph = build_relgraph(
            g.edge_index, g.edge_type, 
            num_base=g.num_base, device=self.device
        )
        rels = self.rel(rel_graph)

        # AI: one scatter-gather pass embeds every node in g
        z = self.node(rels, g)
        return rels, z

    # ---- AI ----------------------------------------------------------------
    @staticmethod
    def _edge_feats(rels, z, edges, edge_rels):
        # src | rel | dst
        return torch.cat([
            z[edges[0]],
            rels[edge_rels],
            z[edges[1]]
        ], dim=1)
    # ---- AI: end -----------------------------------------------------------

    def predict(self, g, inference_edges, inference_rels):
        # ---- AI ------------------------------------------------------------
        rels, z = self.encode(g)

        if torch.is_grad_enabled():
            return self.cls(self._edge_feats(rels, z, inference_edges, inference_rels))

        # No grad: never materialise the (E, 2*out+rel) matrix all at once
        return torch.cat([
            self.cls(self._edge_feats(rels, z, e, r))
            for e, r in zip(inference_edges.split(self.edge_chunk, dim=1),
                            inference_rels.split(self.edge_chunk))
        ])
        # ---- AI: end -------------------------------------------------------

    def forward(self, g_ref, g_pred):
        '''
        Input:
            g_ref: graph we use to create relation graph and run inference
            g_pred: using embeddings from g_ref, predict edges in g_pred
        '''
        inference_edges = g_pred.edge_index
        inference_rels = g_pred.edge_type

        n = g_pred.edge_index.size(1)
        corrupt_head = torch.stack([
            torch.randint(0, g_pred.num_nodes, (n,), device=self.device),
            g_pred.edge_index[1]
        ])
        corrupt_tail = torch.stack([
            g_pred.edge_index[0],
            torch.randint(0, g_pred.num_nodes, (n,), device=self.device)
        ])

        in_edges = torch.cat([
            inference_edges, corrupt_head, corrupt_tail
        ], dim=1)
        in_rels = inference_rels.repeat(3)

        y_hat = self.predict(g_ref, in_edges, in_rels)
        y = torch.ones_like(y_hat)
        y[:n] = g_pred.y[:,None]

        return self.loss(y_hat, y)
