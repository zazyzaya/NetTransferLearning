import time
import cupy, gc

from cuml.cluster import DBSCAN as cuDBSCAN
from cuml.neighbors import NearestNeighbors

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2_contingency
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_completeness_v_measure)

from preprocess_data import DATASETS

# It doesn't like how beefed up the machine is :(
import os
os.environ["OPENBLAS_NUM_THREADS"] = "64"
os.environ["OMP_NUM_THREADS"] = "64"

# Don't try to fit everything if it's more than this value
MAX_FIT = 750_000
EPS = 5
MIN_SAMPLES = 100 # Lots of dupes so hiking this way up

def cramers_v(ct):
    chi2 = chi2_contingency(ct)[0]
    return np.sqrt(chi2 / (ct.sum() * (min(ct.shape) - 1)))

for k,d in DATASETS.items():
    g = torch.load(f'data/{d}.pt', weights_only=False)
    x = g.edge_attr.float()            # stays on CPU
    y = g.y.cpu().numpy()
    train = g.train_mask.cpu().numpy()
    n = x.shape[0]

    # Hash each row to an int64 on the GPU, in chunks
    st = time.time()
    gen = torch.Generator(device='cuda').manual_seed(0)
    w = torch.randint(-2**62, 2**62, (x.shape[1],), device='cuda', generator=gen) | 1
    h = torch.empty(n, dtype=torch.int64, device='cuda')
    for i in range(0, n, 2_000_000):
        xi = x[i:i+2_000_000].cuda().view(torch.int32).long()
        h[i:i+2_000_000] = (xi * w).sum(1)
        del xi

    def dedupe(hv, idx):
        u, inv, cnt = torch.unique(hv, return_inverse=True, return_counts=True)
        first = torch.full((len(u),), len(hv), device='cuda')
        first.scatter_reduce_(0, inv, torch.arange(len(hv), device='cuda'), 'amin')
        return idx[first.cpu()], inv.cpu().numpy(), cnt.cpu().numpy()

    # Uses less memory than just torch.unique() which was OOM'ing on
    # the bigger datasets
    tr_idx = torch.from_numpy(np.flatnonzero(train))
    rep_t, _, cnt = dedupe(h[tr_idx.cuda()], tr_idx)
    rep_a, inv_a, _ = dedupe(h, torch.arange(n))
    xu, xa = x[rep_t].numpy(), x[rep_a].numpy()
    print(f"{k}: {int(train.sum()):,} train rows -> {len(xu):,} unique ({len(xu)/train.sum():.1%})")
    del h; torch.cuda.empty_cache()

    if len(xu) > MAX_FIT:
        rng = np.random.default_rng(0)
        s = rng.choice(len(xu), MAX_FIT, replace=False)
        xu, cnt = xu[s], cnt[s]

    dbs = cuDBSCAN(eps=EPS, min_samples=MIN_SAMPLES)
    dbs.fit(xu, out_dtype='int64', sample_weight=cnt)
    en = time.time()

    # Assign every unique flow to its nearest core point, then expand back
    core = dbs.core_sample_indices_
    labels = np.asarray(dbs.labels_)
    dist, idx = NearestNeighbors(n_neighbors=1).fit(xu[core]).kneighbors(xa)
    dist, idx = np.asarray(dist), np.asarray(idx)
    preds_u = np.where(dist[:,0] <= dbs.eps, labels[core][idx[:,0]], -1)
    preds = preds_u[inv_a]

    # Score on held-out flows
    p, t = preds[~train], y[~train]
    h, c, _ = homogeneity_completeness_v_measure(t, p)
    ct = pd.crosstab(p, t)

    status = f"{k}: {preds.max()+1} clusters, {(p == -1).mean():.1%} noise | " +\
          f"homog {h:.3f}  compl {c:.3f}  NMI {normalized_mutual_info_score(t, p):.3f}  " +\
          f"ARI {adjusted_rand_score(t, p):.3f}  Cramer's V {cramers_v(ct.values):.3f} | Runtime {en-st:.3f}s\n"

    print(status)
    with open(f'logs/DBSCAN/{d}.log', 'a') as f:
        f.write(status)

    torch.save(torch.from_numpy(preds), f'data/edge_estimates/DBSCAN-{d}.pt')

    del g, x, dbs
    gc.collect()
    cupy.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()