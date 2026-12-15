from argparse import ArgumentParser
import json 

import torch 
from torch.optim import Adam 
from tqdm import tqdm 
from sklearn.metrics import roc_auc_score, average_precision_score

from models.full_model import Embedder
from common import load, partition, slim    # AI: + slim
from diag_transfer import diagnose

# NOTE: lines tagged "AI" were written or changed by Claude (2026-12-11).

@torch.no_grad
def test(emb, g_tr, ei_test, rel_test, y_test): 
    # (0.9995808496130775, 0.9898853199183573) after 1 epoch
    preds = []

    for g in g_tr: 
        preds.append(emb.predict(g.to(0), ei_test, rel_test).cpu())  # AI: window to GPU, preds back to CPU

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

        del o 
    torch.cuda.empty_cache()   

    preds = torch.sigmoid(torch.cat(preds)).cpu()
    labels = torch.cat(labels).cpu()
    torch.save((preds,labels), 'transfer-results.pt')

    auc = roc_auc_score(labels, preds)
    ap = average_precision_score(labels, preds)

    inv_auc = roc_auc_score(labels, 1-preds)
    inv_ap = average_precision_score(labels, 1-preds)

    return {
        'AUC': auc,
        'AP': ap, 
        'Inv-AUC': inv_auc,
        'Inv-AP': inv_ap
    }

def log(s, f):
    print('\n'+s) 
    with open(f, 'a') as handle: 
        handle.write(s+'\n') 

def train(hp): 
    torch.manual_seed(hp.seed)

    emb = Embedder(
        hp.rel_dim, hp.r_layers, 
        hp.n_layers, device=hp.device
    )
    g = slim(load('unsw'))       # AI: drop edge_attr etc., and stay on CPU (was load('cic').to(0))
    g.y_raw = g.y.clone()
    g.y = g.y.clamp(0,1)
    gs = partition(g)           # AI: windows are CPU tensors now

    log_file = f'{hp.log_out}/{hp.rel_dim}d-{hp.r_layers}r{hp.n_layers}n-s{hp.seed}.txt'
    with open(log_file, 'w+') as f:
        f.write('')

    n = len(gs) 
    p = torch.randperm(n)

    g_tr = [gs[i] for i in p[int(n//10):]]
    g_test = [gs[i] for i in p[:int(n//10)]]
    
    ei_test = torch.cat([g.edge_index for g in g_test], dim=1)
    rel_test = torch.cat([g.edge_type for g in g_test])
    y_test = torch.cat([g.y for g in g_test])

    opt = Adam(emb.parameters(), lr=hp.lr)

    # Generate every src_graph pred_graph pair randomly 
    pairs = torch.cartesian_prod(torch.arange(len(g_tr)), torch.arange(len(g_tr)))
    pairs = pairs[torch.randperm(pairs.size(0))]

    prog = tqdm(pairs.tolist())
    step = 0 
    for i, j in prog:
        g_i, g_j = g_tr[i].to(0), g_tr[j].to(0)     # AI: move just this pair to the GPU
        
        opt.zero_grad()
        loss = emb.forward(g_i, g_j)
        
        if step % 25 == 0:
            auc,ap = test(
                emb, g_tr,
                ei_test, rel_test, y_test
            )
            if step == 0: 
                log("Rand init: ", log_file)
            log(f"[{step}] Loss: {loss.item():0.4f} AUC: {auc:0.4f}, AP {ap:0.4f}", log_file)

        loss.backward() 
        opt.step()

        step += 1 
        prog.desc = f'[{step}]: {loss.item():0.4f}'
        del g_i, g_j, loss                          # AI
        if step > 1000: 
            break 
        
    auc,ap = test(
        emb, g_tr,
        ei_test, rel_test, y_test
    )
    log(f"AUC: {auc:0.4f}, AP {ap:0.4f}", log_file)

    # Cleanup 
    del g, gs, g_tr, g_test
    del ei_test, rel_test, y_test 
    torch.cuda.empty_cache()

    g = slim(load('cic'))          # AI: + slim. No clamp, stays on CPU
    gs = partition(g)
    #diagnose(emb, gs, 'unsw', max_windows=50)
    metrics = test_transfer(emb, gs)
    log(json.dumps(metrics, indent=1), log_file)
    

if __name__ == '__main__': 
    ap = ArgumentParser()
    ap.add_argument('seed', type=int) # Positional, required
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--device', type=int, default=-1)
    ap.add_argument('--r-layers', type=int, default=4)
    ap.add_argument('--n-layers', type=int, default=4)
    ap.add_argument('--rel-dim', type=int, default=32)
    ap.add_argument('--log-out', type=str, default='logs/training')

    args = ap.parse_args()
    if args.device == -1: 
        args.device = 'cpu'

    train(args)