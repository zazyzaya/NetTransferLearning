import torch
from torch_geometric.data import Data 
from torch_geometric.utils import scatter

from preprocess_data import DATASETS

def build_relgraph(ei, edge_estimates, num_nodes=None, num_rels=None, device='cpu'):
    ei = ei.to(device) 
    edge_estimates = edge_estimates.to(device) 

    # Lowest is -1 for "noise" but just make everything between 0-k
    edge_estimates = edge_estimates + 1
    rel_tuples = torch.cat([ei, edge_estimates[None, :]])
    uq_edges = rel_tuples.unique(dim=1)

    # Create graph of relations from src <- dst
    inv_edges = uq_edges[[1,0,2]] # Makes a copy
    inv_edges[2] += inv_edges[2].max() + 1
    uq_edges = torch.cat([uq_edges, inv_edges], dim=1)

    edge_index, edge_type = uq_edges[:2], uq_edges[2:]

    # Infer if not provided
    if num_nodes is None: 
        num_nodes = edge_index.max()+1 
    if num_rels is None: 
        num_rels = edge_type.max()+1

    # Copied from ULTRA code
    Eh = torch.vstack([edge_index[0], edge_type]).T.unique(dim=0)  # (num_edges, 2)
    Dh = scatter(torch.ones_like(Eh[:, 1]), Eh[:, 0], dim_size=num_nodes, reduce='sum')

    EhT = torch.sparse_coo_tensor(
        torch.flip(Eh, dims=[1]).T,
        torch.ones(Eh.shape[0], device=device) / Dh[Eh[:, 0]],
        (num_rels, num_nodes)
    )
    Eh = torch.sparse_coo_tensor(
        Eh.T,
        torch.ones(Eh.shape[0], device=device),
        (num_nodes, num_rels)
    )
    Et = torch.vstack([edge_index[1], edge_type]).T.unique(dim=0)  # (num_edges, 2)

    Dt = scatter(torch.ones_like(Et[:, 1]), Et[:, 0], dim_size=num_nodes, reduce='sum')
    assert not (Dt[Et[:, 0]] == 0).any()

    EtT = torch.sparse_coo_tensor(
        torch.flip(Et, dims=[1]).T,
        torch.ones(Et.shape[0], device=device) / Dt[Et[:, 0]],
        (num_rels, num_nodes)
    )
    Et = torch.sparse_coo_tensor(
        Et.T,
        torch.ones(Et.shape[0], device=device),
        (num_nodes, num_rels)
    )

    Ahh = torch.sparse.mm(EhT, Eh).coalesce()
    Att = torch.sparse.mm(EtT, Et).coalesce()
    Aht = torch.sparse.mm(EhT, Et).coalesce()
    Ath = torch.sparse.mm(EtT, Eh).coalesce()

    def _typed(A, t):
        idx = A.indices().T
        return torch.cat([idx, torch.full((idx.size(0), 1), t, dtype=torch.long, device=idx.device)], dim=1)

    hh_edges = _typed(Ahh, 0)  # head to head
    tt_edges = _typed(Att, 1)  # tail to tail
    ht_edges = _typed(Aht, 2)  # head to tail
    th_edges = _typed(Ath, 3)  # tail to head

    rel_graph = Data(
        edge_index=torch.cat([hh_edges[:, [0, 1]].T, tt_edges[:, [0, 1]].T, ht_edges[:, [0, 1]].T, th_edges[:, [0, 1]].T], dim=1),
        edge_type=torch.cat([hh_edges[:, 2], tt_edges[:, 2], ht_edges[:, 2], th_edges[:, 2]], dim=0),
        num_nodes=num_rels,
        num_relations=4
    )

    return rel_graph

def load(gname, edge_est_method='DBSCAN', force=False): 
    gname = DATASETS[gname]
    
    g = torch.load(f'data/{gname}.pt', weights_only=False)
    if hasattr(g, 'rel_graph') and not force:
        return g 
    
    ef = torch.load(f'data/edge_estimates/{edge_est_method}-{gname}.pt', weights_only=False)
    rel_graph = build_relgraph(g.edge_index, ef, device=0)
    
    g.rel_graph = rel_graph
    g.edge_preds = ef 
    torch.save(g, f'data/{gname}.pt')
    return g 