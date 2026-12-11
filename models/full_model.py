import torch 
from torch import nn 

from models.rel_graph_embedder import RelGraphEmbedder
from models.node_embedder import NodeAttnEncoder
from to_relation_graph import build_relgraph

class Embedder(nn.Module): 
    def __init__(self, rel_size, rel_layers, node_kwargs=dict(), rel_kwargs=dict(), device='cpu', window=60*60):
        super().__init__()

        self.rel = RelGraphEmbedder(rel_size, rel_layers, device=device, **rel_kwargs)
        self.node = NodeAttnEncoder(rel_size, **node_kwargs).to(device)  
        self.cls = nn.Linear(self.node.out_dim*2 + rel_size, 1, device=device)
        self.loss = nn.BCEWithLogitsLoss()
        
        self.window = window 
        self.device = device

    def encode(self, g, inference_edges, inference_rels): 
        rel_graph = build_relgraph(g.edge_index, g.edge_type, device=self.device)
        rels = self.rel(rel_graph)
        z = self.node.forward(rels, g, torch.arange(g.num_nodes))

        # src | rel | dst
        z = torch.cat([
            z[inference_edges[0]], 
            rels[inference_rels], 
            z[inference_edges[1]]
        ], dim=1)

        return z

    def predict(self, g, inference_edges, inference_rels): 
        z = self.encode(g, inference_edges, inference_rels,)
        return self.cls(z)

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

