import torch 
from torch.optim import Adam 
from tqdm import tqdm 
from sklearn.metrics import roc_auc_score, average_precision_score

from models.full_model import Embedder
from common import load, partition

@torch.no_grad
def test(emb, g_tr, ei_test, rel_test, y_test): 
    # (0.9995808496130775, 0.9898853199183573) after 1 epoch
    preds = []

    for g in g_tr: 
        preds.append(emb.predict(g, ei_test, rel_test))

    preds = torch.stack(preds)
    torch.save((preds, y_test), 'results.pt')

    preds = preds.mean(dim=0).cpu()
    y_test = y_test.cpu() 

    auc = roc_auc_score(y_test, preds)
    ap = average_precision_score(y_test, preds)

    return auc,ap

@torch.no_grad
def test_transfer(emb, other): 
    preds = []
    labels = []

    for o in tqdm(other): 
        o = o.to(0)
        preds.append(emb.predict(o, o.edge_index, o.edge_type).cpu())
        labels.append(o.y.clamp(0,1).cpu())

        # Somehow still OOM'ing?
        del o 
        torch.cuda.empty_cache()

    preds = torch.cat(preds).cpu()
    labels = torch.cat(labels).cpu()
    torch.save((preds,labels), 'transfer-results.pt')

    auc = roc_auc_score(labels, preds)
    ap = average_precision_score(labels, preds)

    return auc,ap


def train(): 
    emb = Embedder(32, 4, device=0)
    g = load('unsw').to(0)
    g.y = g.y.clamp(0,1)
    gs = partition(g)

    n = len(gs) 
    p = torch.randperm(n)

    g_tr = [gs[i] for i in p[int(n//10):]]
    g_test = [gs[i] for i in p[:int(n//10)]]
    
    ei_test = torch.cat([g.edge_index for g in g_test], dim=1)
    rel_test = torch.cat([g.edge_type for g in g_test])
    y_test = torch.cat([g.y for g in g_test])

    opt = Adam(emb.parameters(), lr=0.001)

    # Generate every src_graph pred_graph pair randomly 
    pairs = torch.cartesian_prod(torch.arange(len(g_tr)), torch.arange(len(g_tr)))
    pairs = pairs[torch.randperm(pairs.size(0))]

    prog = tqdm(pairs.tolist())
    step = 0 
    for i, j in prog:
        g_i, g_j = g_tr[i], g_tr[j]

        opt.zero_grad()
        loss = emb.forward(g_i, g_j)
        loss.backward() 
        opt.step()

        step += 1 
        prog.desc = f'[{step}]: {loss.item():0.4f}'

    # Cleanup 
    del g, gs, g_tr, g_test
    torch.cuda.empty_cache()

    g = load('cic')
    g.y = g.y.clamp(0,1)
    gs = partition(g)
    metrics = test_transfer(emb,gs)
    print(metrics)
    

if __name__ == '__main__': 
    train()