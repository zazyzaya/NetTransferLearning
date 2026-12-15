'''
***    WARNING   ***
*** AI GENERATED ***

Diagnostics for the inverted CIC transfer result (AUC ~0.04).

Call from train.py right after training, before the cleanup block:

    from diag_transfer import diagnose
    diagnose(emb, g_test, 'unsw')          # UNSW test windows, self-context
    ...                                    # (existing cleanup, load cic, partition)
    diagnose(emb, gs, 'cic')               # CIC windows, self-context

Run it on the windows before g.y is clamped if you want per-class AUCs
(otherwise only the binary numbers are printed). Needs no change to the model.

What it prints, per dataset:
  1. Mean score of real benign / real attack / corrupted-head / corrupted-tail
     edges, built exactly like Embedder.forward builds them, but with the
     window as its own context (the test_transfer protocol).
  2. AUC of the model score, and of two label-free baselines that use only
     endpoint degree in the window. If -min_degree alone gives a CIC AUC near
     the model's 0.04 (or near 0.96 when flipped), the score is mostly
     "how active are the endpoints", whose direction w.r.t. attacks is
     dataset-dependent.
  3. Per-attack-class AUC (attack class c vs benign) when y is not clamped.
  4. Per-window AUC spread: is the inversion everywhere, or a few big windows?
'''
import torch
from collections import defaultdict
from sklearn.metrics import roc_auc_score
from torch_geometric.utils import degree


def _auc(y, s):
    y, s = y.numpy(), s.numpy()
    if y.min() == y.max():
        return float('nan')
    return roc_auc_score(y, s)


@torch.no_grad()
def diagnose(emb, windows, name, device=0, max_windows=None):
    emb.eval()
    S, Y, MINDEG, SUMDEG, WIN = [], [], [], [], []
    corrupt = defaultdict(list)

    for w, o in enumerate(windows[:max_windows]):
        o = o.to(device)
        ei, rel = o.edge_index, o.edge_type
        n = ei.size(1)

        # Real edges, window as its own context (same as test_transfer)
        s = emb.predict(o, ei, rel).view(-1).cpu()

        # Corrupted edges, same recipe as Embedder.forward
        ch = torch.stack([torch.randint(0, o.num_nodes, (n,), device=ei.device), ei[1]])
        ct = torch.stack([ei[0], torch.randint(0, o.num_nodes, (n,), device=ei.device)])
        corrupt['head'].append(emb.predict(o, ch, rel).view(-1).cpu())
        corrupt['tail'].append(emb.predict(o, ct, rel).view(-1).cpu())

        # Label-free baseline: endpoint degree in this window
        deg = (degree(ei[0], o.num_nodes) + degree(ei[1], o.num_nodes))
        d_src, d_dst = deg[ei[0]], deg[ei[1]]
        MINDEG.append(torch.minimum(d_src, d_dst).cpu())
        SUMDEG.append((d_src + d_dst).cpu())

        S.append(s)
        Y.append(o.y.cpu())
        WIN.append(torch.full((n,), w))
        del o
        torch.cuda.empty_cache()

    s, y_raw, win = torch.cat(S), torch.cat(Y), torch.cat(WIN)
    y = y_raw.clamp(0, 1)
    mindeg, sumdeg = torch.cat(MINDEG), torch.cat(SUMDEG)

    print(f'===== {name}: {len(s):,} edges, {y.float().mean():.3%} attack =====')
    print('1. mean logit')
    print(f'   real benign   {s[y == 0].mean():+.3f}')
    print(f'   real attack   {s[y == 1].mean():+.3f}')
    for k, v in corrupt.items():
        print(f'   corrupt {k:5s} {torch.cat(v).mean():+.3f}')

    print('2. AUC (attack = positive)')
    print(f'   model score       {_auc(y, s):.4f}')
    print(f'   -min endpoint deg {_auc(y, -mindeg):.4f}   (label-free)')
    print(f'   -sum endpoint deg {_auc(y, -sumdeg):.4f}   (label-free)')
    print(f'   corr(score, log1p(min deg)) = '
          f'{torch.corrcoef(torch.stack([s, mindeg.log1p()]))[0, 1]:+.3f}')

    if y_raw.max() > 1:
        print('3. per-class AUC vs benign')
        names = getattr(windows[0], 'label_names', None)
        for c in y_raw.unique().tolist():
            if c == 0:
                continue
            m = (y_raw == 0) | (y_raw == c)
            lbl = names[c] if names is not None else c
            print(f'   {str(lbl):25s} n={int((y_raw == c).sum()):>9,}  '
                  f'AUC {_auc((y_raw[m] == c).long(), s[m]):.4f}')

    print('4. per-window AUC (windows with both classes)')
    aucs, sizes = [], []
    for w in win.unique().tolist():
        m = win == w
        a = _auc(y[m], s[m])
        if a == a:  # not nan
            aucs.append(a)
            sizes.append(int(m.sum()))
    if aucs:
        a = torch.tensor(aucs)
        print(f'   {len(aucs)} windows: median {a.median():.3f}, '
              f'min {a.min():.3f}, max {a.max():.3f}, '
              f'frac < 0.5 = {(a < 0.5).float().mean():.2f}')
        top = sorted(zip(sizes, aucs), reverse=True)[:5]
        print('   largest windows (edges, AUC):', [(n, round(x, 3)) for n, x in top])
    return dict(score=s, y=y_raw, window=win, mindeg=mindeg)
