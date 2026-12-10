import torch 
from torch import nn 

from models.rel_graph_embedder import RelGraphEmbedder
from models.node_embedder import NodeAttnEncoder

class Embedder(nn.Module): 
    def __init__(self, rel_size, rel_layers, node_kwargs=dict(), rel_kwargs=dict(), device='cpu', window=60*60):
        super().__init__()

        self.rel = RelGraphEmbedder(rel_size, rel_layers, device=device, **rel_kwargs)
        self.node = NodeAttnEncoder(rel_size, **node_kwargs)
        self.cls = nn.Linear(self.node.out_dim*2 + rel_size, 1, device=device)
        self.loss = nn.BCEWithLogitsLoss()
        
        self.window = window 
        self.device = device

    def encode(self, g, batch, times, corrupt_src=False, corrupt_dst=False): 
        if not corrupt_dst and not corrupt_dst: 
            nodes = torch.cat([
                g.edge_index[0][batch], 
                g.edge_index[1][batch]
            ], dim=0)

        elif corrupt_src: 
            nodes = torch.cat([
                torch.randint(0,g.num_nodes,batch.size(0), device=self.device), 
                g.edge_index[1][batch]
            ], dim=0)

        else: 
            nodes = torch.cat([
                g.edge_index[0][batch],
                torch.randint(0,g.num_nodes,batch.size(0), device=self.device)
            ], dim=0)

        times = times.repeat(2)

        rels = self.rel(g.rel_graph)
        z = self.node.forward(rels, g, nodes, times, window=self.window)

        z = torch.cat([z[:batch.size(0)], rels[g.edge_preds], z[batch.size(0):]])
        return z

    def predict(self, g, batch, times, corrupt_src=False, corrupt_dst=False): 
        z = self.encode(g, batch, times, corrupt_src, corrupt_dst)
        return self.cls(z)

    def forward(self, g, batch, times): 
        '''
        Input: 
            g: the full graph 
            batch: list of edge ids we're training on 
            times: timestamp of each edge 
        '''
        pos = self.predict(g, batch, times) 
        neg = torch.cat([
            self.predict(g, batch, times, corrupt_src=True),
            self.predict(g, batch, times, corrupt_dst=True)
        ])

        y_hat = torch.cat([pos, neg])
        y = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])

        return self.loss(y_hat, y)

