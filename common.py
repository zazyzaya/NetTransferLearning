import torch 

# Dir names
HOME = '/raid1_12tb/datasets/NetFlows'
DATASETS = {
    'unsw': 'NF-UNSW-NB15-v3',
    'botnet': 'NF-BoT-IoT-v3',
    'iot': 'NF-ToN-IoT-v3',
    'cic': 'NF-CICIDS2018-v3'
}


def load(gname, edge_est_method='DBSCAN'): 
    gname = DATASETS[gname]
    
    g = torch.load(f'data/{gname}.pt', weights_only=False)
    ef = torch.load(f'data/edge_estimates/{edge_est_method}-{gname}.pt', weights_only=False)

    # Holdover from prior version 
    no_change = True 
    for attr in ['rel_graph', 'train_mask', 'val_mask', 'test_mask', 'edge_preds']:
        if hasattr(g, attr):
            del g[attr]
            no_change = False 

    if not no_change: 
        torch.save(g, f'data/{gname}.pt')

    # Edges marked as noise are set to -1. This keeps labels between 0-k
    ef = ef + 1
    g.edge_type = ef 
    g.num_base = int(ef.max()) + 1
    return g 

def partition(g, chunk_len=60*60*1000):
    windows = g.ts // chunk_len
    uq, inv = windows.unique(sorted=True, return_inverse=True)
    order = inv.argsort(stable=True)
    counts = torch.bincount(inv, minlength=uq.numel())

    # This is a cool function. I never knew data objects could do this
    return [g.edge_subgraph(idx) for idx in order.split(counts.tolist())]

# ---- AI (Claude, 2026-12-11) ------------------------------------------------
# Attributes the Embedder actually reads. edge_attr (~200 float32 columns) is
# by far the biggest tensor and the model never touches it, so it should not
# ride along to the GPU in every window.
MODEL_ATTRS = ('edge_index', 'edge_type', 'ts', 'ts_end', 'y', 'y_raw', 'num_base')

def slim(g, keep=MODEL_ATTRS):
    '''Copy of g with only `keep` (plus num_nodes, label_names). Shares tensors.'''
    from torch_geometric.data import Data
    out = Data(num_nodes=g.num_nodes)
    for k in keep:
        if k in g:
            out[k] = g[k]
    if 'label_names' in g:
        out.label_names = g.label_names
    return out
# ---- AI: end ----------------------------------------------------------------
