"""
***    WARNING   ***
*** AI GENERATED ***

Per-dataset, per-feature distribution analysis for the NetFlow v3 edge features.

For every edge feature of every dataset this decides what kind of feature it is
(constant / binary / categorical / noise / numeric) and finds the best-fitting
distribution out of a small candidate set. No column is known by name: the kind
comes from the values alone, by these rules in order (see `decide_kind`):

    1 distinct value                              -> constant
    not a number                                  -> categorical
    2 distinct values                             -> binary
    at most --low-card distinct values            -> categorical
    uniformly spread over its range               -> noise (a random id)
    some distribution fits (KS < 0.15)            -> numeric
    nothing fits, at most --max-categories values -> categorical
    nothing fits, more values than that           -> numeric Nothing is aligned or
shared across datasets: each dataset is analysed on its own.

Usage
-----
    python analyze_features.py                      # all four datasets
    python analyze_features.py botnet unsw          # a subset
    python analyze_features.py --nrows 500000       # quick look
    python analyze_features.py --benign-only        # fit on benign flows only
    python analyze_features.py --no-plots

Outputs (in --out, default ./feature_fits)
------------------------------------------
    <dataset>_summary.csv   one row per feature: kind, basic stats, best fit
    <dataset>_fits.csv      one row per (feature, part, family): params + scores
    <dataset>_cdfs.png      empirical CDF vs. the three best fits, per feature
    summary.md              the summary tables for all datasets, human readable

How the fitting works
---------------------
The features are mostly integers with heavy ties (and often a big spike at 0),
so plain density likelihoods and KS p-values are not meaningful. Instead:

  * Each column is reduced to (unique value, count), then to a set of cells
    that tile the real line, with cell edges halfway between neighbouring
    observed values. For an integer column that is the usual [k-0.5, k+0.5].
    Columns with many distinct values are merged down to at most --max-cells.
  * Every candidate family is fit by maximum likelihood on those cells:
    P(cell) = F(upper) - F(lower). All families see exactly the same cells, so
    continuous and discrete families are directly comparable.
  * `best_fit` is the simplest family whose KS distance is within 0.01 of the
    AIC winner's (`aic_best`), so e.g. exponential is preferred over a gamma
    with shape ~1.
  * Families are ranked by AIC. With millions of rows the best family is always
    "significantly" better than the rest, so the number to actually look at is
    the KS distance (max gap between empirical and fitted CDF, 0 = perfect).
    It says whether the best family is any good in absolute terms.
  * Families with support [0, inf) are fit to x - min(x).
  * If a column has a noticeable spike at its minimum (usually 0), the fit is
    repeated on the rest of the values only (part = "tail"), since "spike at
    zero + nice distribution elsewhere" is very common in flow data.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

import preprocess_data as pp

# Nothing below knows any column by name: the kind of a feature is decided
# from its values alone (see `decide_kind`).
LOW_CARD = 32          # <= this many distinct values: categorical, no questions
MAX_CATEGORIES = 2048  # most distinct values a column may have and still be
                       # called categorical when no distribution fits it
MIN_NOISE_ROWS = 500   # need this many rows above the spike to call it noise
SPIKE_FRAC = 0.05    # refit the tail if >= this fraction sits on the minimum
KS_GOOD, KS_OK = 0.05, 0.15
# AIC always prefers the more flexible family at these sample sizes, even when
# the gain is invisible (gamma with shape 1.003 over exponential). `pick` is the
# simplest family whose KS is within this much of the AIC winner's.
KS_TIE = 0.01
SIMPLICITY = ['exponential', 'normal', 'poisson', 'lognormal1p', 'gamma',
              'weibull', 'lomax', 'neg_binomial']


# --------------------------------------------------------------------------
# Candidate families
# --------------------------------------------------------------------------
# Each family works on unconstrained parameters `t` (positive parameters are
# optimised in log space) and exposes cdf / sf on already-shifted data.

def _moments(y, w):
    n = w.sum()
    m = (y * w).sum() / n
    v = (w * (y - m) ** 2).sum() / n
    return m, max(v, 1e-12)


class Family:
    name = ''
    discrete = False
    shifted = True          # fit to x - min(x) rather than to x

    def init(self, y, w):
        raise NotImplementedError

    def dist(self, t):
        raise NotImplementedError

    def params(self, t):
        raise NotImplementedError

    # Subclasses may transform the argument (see LogNormal1p)
    def arg(self, b):
        return b

    def cdf(self, b, t):
        return self.dist(t).cdf(self.arg(b))

    def sf(self, b, t):
        return self.dist(t).sf(self.arg(b))


class Normal(Family):
    name, shifted = 'normal', False

    def init(self, y, w):
        m, v = _moments(y, w)
        return [m, np.log(np.sqrt(v))]

    def dist(self, t):
        return stats.norm(t[0], np.exp(t[1]))

    def params(self, t):
        return {'mu': t[0], 'sigma': np.exp(t[1])}


class Exponential(Family):
    name = 'exponential'

    def init(self, y, w):
        m, _ = _moments(y, w)
        return [np.log(m)]

    def dist(self, t):
        return stats.expon(scale=np.exp(t[0]))

    def params(self, t):
        return {'scale': np.exp(t[0])}


class Gamma(Family):
    name = 'gamma'

    def init(self, y, w):
        m, v = _moments(y, w)
        return [np.log(m * m / v), np.log(v / m)]

    def dist(self, t):
        return stats.gamma(np.exp(t[0]), scale=np.exp(t[1]))

    def params(self, t):
        return {'shape': np.exp(t[0]), 'scale': np.exp(t[1])}


class Weibull(Family):
    name = 'weibull'

    def init(self, y, w):
        m, v = _moments(y, w)
        c = np.clip((np.sqrt(v) / m) ** -1.086, 0.1, 10)
        return [np.log(c), np.log(m)]

    def dist(self, t):
        return stats.weibull_min(np.exp(t[0]), scale=np.exp(t[1]))

    def params(self, t):
        return {'shape': np.exp(t[0]), 'scale': np.exp(t[1])}


class Lomax(Family):
    """Pareto type II: power-law tail, support starts at 0."""
    name = 'lomax'

    def init(self, y, w):
        m, _ = _moments(y, w)
        return [np.log(2.0), np.log(m)]

    def dist(self, t):
        return stats.lomax(np.exp(t[0]), scale=np.exp(t[1]))

    def params(self, t):
        return {'shape': np.exp(t[0]), 'scale': np.exp(t[1])}


class LogNormal1p(Family):
    """log1p(x - min) ~ Normal(mu, sigma)."""
    name = 'lognormal1p'

    def init(self, y, w):
        m, v = _moments(np.log1p(y), w)
        return [m, np.log(np.sqrt(v))]

    def dist(self, t):
        return stats.norm(t[0], np.exp(t[1]))

    def arg(self, b):
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(b > -1, np.log1p(np.maximum(b, -1)), -np.inf)

    def params(self, t):
        return {'mu': t[0], 'sigma': np.exp(t[1])}


class Poisson(Family):
    name, discrete = 'poisson', True

    def init(self, y, w):
        m, _ = _moments(y, w)
        return [np.log(m)]

    def dist(self, t):
        return stats.poisson(np.exp(t[0]))

    def arg(self, b):
        return np.floor(b)

    def params(self, t):
        return {'mu': np.exp(t[0])}


class NegBinomial(Family):
    """Parametrised by dispersion n and mean; geometric is n = 1."""
    name, discrete = 'neg_binomial', True

    def init(self, y, w):
        m, v = _moments(y, w)
        n = m * m / (v - m) if v > m * 1.01 else 100.0
        return [np.log(n), np.log(m)]

    def dist(self, t):
        n, m = np.exp(t[0]), np.exp(t[1])
        return stats.nbinom(n, n / (n + m))

    def arg(self, b):
        return np.floor(b)

    def params(self, t):
        return {'n': np.exp(t[0]), 'mean': np.exp(t[1])}


FAMILIES = [Normal(), Exponential(), Gamma(), Weibull(), Lomax(),
            LogNormal1p(), Poisson(), NegBinomial()]


# --------------------------------------------------------------------------
# Fitting on cells
# --------------------------------------------------------------------------

def make_cells(vals, counts, max_cells):
    """
    vals: sorted unique values, counts: their multiplicities.
    Returns (inner_edges, weights): len(weights) == len(inner_edges) + 1 and the
    cells are (-inf, e0], (e0, e1], ..., (e_last, inf).
    """
    mids = (vals[:-1] + vals[1:]) / 2.0
    if len(mids) + 1 > max_cells:
        cum = np.cumsum(counts)[:-1] / counts.sum()
        half = max_cells // 2
        # half the edges evenly spaced in probability mass (resolves the body)
        by_mass = np.searchsorted(cum, np.linspace(0, 1, half, endpoint=False))
        # half evenly spaced in log value (resolves the tail)
        span = mids - mids[0]
        grid = np.geomspace(max(span[1], 1e-12), span[-1], half)
        by_value = np.searchsorted(span, grid)
        keep = np.unique(np.clip(np.concatenate([by_mass, by_value]),
                                 0, len(mids) - 1))
        mids = mids[keep]
        weights = np.add.reduceat(counts, np.concatenate([[0], keep + 1]))
    else:
        weights = counts
    return mids, weights.astype(float)


def cell_probs(fam, t, edges):
    """Probability of each cell, computed from whichever tail is accurate."""
    cdf = np.concatenate([[0.0], fam.cdf(edges, t), [1.0]])
    sf = np.concatenate([[1.0], fam.sf(edges, t), [0.0]])
    p = np.where(cdf[:-1] > 0.5, sf[:-1] - sf[1:], cdf[1:] - cdf[:-1])
    return np.clip(p, 1e-300, None)


def fit_family(fam, edges, weights, y, w):
    """Maximum likelihood on cells. Returns a dict or None on failure."""
    n = weights.sum()

    def nll(t):
        with np.errstate(all='ignore'):
            p = cell_probs(fam, t, edges)
            val = -(weights * np.log(p)).sum() / n
        return val if np.isfinite(val) else 1e30

    try:
        t0 = np.asarray(fam.init(y, w), dtype=float)
        if not np.all(np.isfinite(t0)):
            return None
        res = optimize.minimize(nll, t0, method='Nelder-Mead',
                                options={'maxiter': 600, 'xatol': 1e-5,
                                         'fatol': 1e-9})
        t, val = (res.x, res.fun) if res.fun < nll(t0) else (t0, nll(t0))
        if val >= 1e29:
            return None
        with np.errstate(all='ignore'):
            ecdf = np.cumsum(weights)[:-1] / n
            ks = float(np.max(np.abs(ecdf - fam.cdf(edges, t)))) if len(edges) else 0.0
    except Exception:
        return None

    k = len(t)
    return {
        'family': fam.name,
        'nll_per_obs': val,
        'aic': 2 * k + 2 * val * n,
        'bic': k * np.log(n) + 2 * val * n,
        'ks': ks,
        'params': {a: float(b) for a, b in fam.params(t).items()},
        '_t': t,
    }


def fit_all(vals, counts, max_cells):
    """Fit every applicable family to a (values, counts) sample."""
    loc = float(vals[0])
    integer = bool(np.all(vals == np.round(vals)))
    out = []
    for fam in FAMILIES:
        if fam.discrete and not integer:
            continue
        shift = loc if fam.shifted else 0.0
        y = vals - shift
        edges, weights = make_cells(y, counts, max_cells)
        r = fit_family(fam, edges, weights, y, counts.astype(float))
        if r is not None:
            r['loc'] = shift
            out.append(r)
    out.sort(key=lambda r: r['aic'])
    for r in out:
        r['delta_aic'] = r['aic'] - out[0]['aic']
    return out


# --------------------------------------------------------------------------
# Per-feature analysis
# --------------------------------------------------------------------------

def pick_simplest(fits):
    if not fits:
        return None
    ok = [r for r in fits if r['ks'] <= fits[0]['ks'] + KS_TIE]
    return min(ok, key=lambda r: SIMPLICITY.index(r['family']))


def grade(ks):
    return 'good' if ks < KS_GOOD else 'ok' if ks < KS_OK else 'poor'


def uniform_ks(vals, counts):
    """
    KS distance between the sample and a uniform distribution over its own
    range. Close to 0 means every value in the range is about equally likely,
    which is what a random identifier looks like (and what no real traffic
    measurement looks like).
    """
    lo, hi = vals[0], vals[-1]
    if hi <= lo:
        return 1.0
    ecdf = np.cumsum(counts) / counts.sum()
    if np.all(vals == np.round(vals)):
        cdf = (vals - lo + 1) / (hi - lo + 1)
    else:
        cdf = (vals - lo) / (hi - lo)
    return float(np.max(np.abs(ecdf - cdf)))


def decide_kind(numeric, n_unique, fit_ks, unif_ks,
                low_card=LOW_CARD, max_categories=MAX_CATEGORIES):
    """
    The whole decision, in order. Returns (kind, reason), kind being one of
    constant / binary / categorical / noise / numeric.

    fit_ks:  KS distance of the best-fitting family (the better of the fit to
             all values and the fit to the values above the minimum spike).
    unif_ks: KS distance to a uniform distribution, or None if not tested.
    """
    if n_unique <= 1:
        return 'constant', 'single value'
    if not numeric:
        return 'categorical', 'non-numeric'
    if n_unique == 2:
        return 'binary', 'two values'
    if n_unique <= low_card:
        return 'categorical', f'only {n_unique} distinct values'
    if unif_ks is not None and unif_ks < KS_GOOD:
        return 'noise', (f'values are spread uniformly over their range '
                         f'(ks={unif_ks:.3f}), looks like a random id')
    if fit_ks is not None and fit_ks < KS_OK:
        return 'numeric', f'a distribution fits (ks={fit_ks:.3f})'
    ks_txt = 'n/a' if fit_ks is None else f'{fit_ks:.3f}'
    if n_unique <= max_categories:
        return 'categorical', (f'no distribution fits (ks={ks_txt}) and '
                               f'{n_unique} distinct values is few enough to embed')
    return 'numeric', (f'no distribution fits (ks={ks_txt}), but {n_unique} '
                       f'distinct values is too many to be categories')


def suggest(kind, best, spike_frac, tail_best):
    """A first guess at a normalisation, to be reviewed, not trusted."""
    if kind == 'constant':
        return 'drop'
    if kind == 'noise':
        return 'drop (random id)'
    if kind == 'binary':
        return 'keep as 0/1'
    if kind == 'categorical':
        return 'embedding / one-hot'
    if best is None:
        return 'empirical CDF'

    by_family = {
        'normal': 'z-score',
        'exponential': 'divide by scale (or 1-exp(-x/scale))',
        'gamma': 'fitted CDF (or log1p + z-score)',
        'weibull': 'fitted CDF (or log1p + z-score)',
        'lomax': 'log1p + z-score',
        'lognormal1p': 'log1p + z-score',
        'poisson': 'sqrt (or z-score)',
        'neg_binomial': 'log1p + z-score',
    }
    if (tail_best is not None and grade(best['ks']) != 'good'
            and tail_best['ks'] < best['ks']):
        inner = (by_family[tail_best['family']]
                 if grade(tail_best['ks']) != 'poor' else 'empirical CDF')
        return f'is-minimum flag + [{inner}] on the rest'
    if grade(best['ks']) == 'poor':
        return 'empirical CDF (no family fits)'
    return by_family[best['family']]


def infer_kinds(feats, max_cells=2000, low_card=LOW_CARD,
                max_categories=MAX_CATEGORIES, verbose=True):
    """
    Decide the kind of every column of `feats`. This is the entry point
    `preprocess_data.fit_normalizer` uses. Returns {column: summary row}; the
    row has 'kind' and 'reason' plus the statistics behind them.
    """
    out = {}
    for name in feats.columns:
        row, _, _ = analyze_column(name, feats[name], max_cells, low_card,
                                   max_categories)
        out[name] = row
        if verbose:
            print(f"  {name:32s} {row['kind']:11s} {row['reason']}")
    return out


def weighted_quantiles(vals, counts, qs):
    cum = np.cumsum(counts) / counts.sum()
    return [float(vals[min(np.searchsorted(cum, q), len(vals) - 1)]) for q in qs]


def analyze_column(name, col, max_cells=2000, low_card=LOW_CARD,
                   max_categories=MAX_CATEGORIES):
    """Returns (summary_row, fit_rows, plot_payload)."""
    n_total = len(col)
    row = {'feature': name, 'dtype': str(col.dtype), 'n': n_total}
    fits_rows, plot = [], None

    numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
    if numeric:
        arr = col.to_numpy(dtype=float)
        bad = ~np.isfinite(arr)
        row['n_missing'] = int(bad.sum())
        arr = arr[~bad]
        vals, counts = np.unique(arr, return_counts=True)
    else:
        row['n_missing'] = int(col.isna().sum())
        vc = col.dropna().astype(str).value_counts()
        vals, counts = vc.index.to_numpy(), vc.to_numpy()

    n = int(counts.sum())
    row['n_unique'] = len(vals)
    if n == 0:
        row.update(kind='constant', reason='all missing', suggested='drop')
        return row, fits_rows, plot

    top = np.argsort(counts)[::-1][:5]
    row['top_values'] = '; '.join(f'{vals[i]:g}' if numeric else str(vals[i])
                                  for i in top)
    row['mode_frac'] = float(counts.max() / n)

    best = tail_best = None
    fits = []
    unif = None
    spike = 0.0
    if numeric:
        integer = bool(np.all(vals == np.round(vals)))
        m, v = _moments(vals, counts.astype(float))
        sd = np.sqrt(v)
        q = weighted_quantiles(vals, counts, [0.01, 0.25, 0.5, 0.75, 0.99])
        spike = float(counts[0] / n)
        row.update(
            integer_valued=integer, min=float(vals[0]), max=float(vals[-1]),
            mean=m, std=sd,
            skew=float((counts * (vals - m) ** 3).sum() / n / sd ** 3) if sd > 0 else 0.0,
            p01=q[0], p25=q[1], median=q[2], p75=q[3], p99=q[4],
            zero_frac=float(counts[vals == 0].sum() / n),
            min_frac=spike,
        )

    if numeric and len(vals) > low_card:
        fits = fit_all(vals, counts, max_cells)
        for r in fits:
            fits_rows.append({'feature': name, 'part': 'all', **r})
        best = pick_simplest(fits)

        tail_fits = []
        if spike >= SPIKE_FRAC and len(vals) >= 4:
            tail_fits = fit_all(vals[1:], counts[1:], max_cells)
            for r in tail_fits:
                fits_rows.append({'feature': name, 'part': 'tail', **r})
            tail_best = pick_simplest(tail_fits)

        if best is not None:
            others = [r for r in fits if r is not best]
            second = others[0] if others else None
            row.update(
                aic_best=fits[0]['family'],
                best_fit=best['family'], ks=best['ks'], fit_quality=grade(best['ks']),
                params=json.dumps({k: float(f'{x:.6g}') for k, x in best['params'].items()}),
                loc=best['loc'],
                runner_up=second['family'] if second else '',
                runner_up_ks=second['ks'] if second else np.nan,
            )
        if tail_best is not None:
            row.update(
                tail_best_fit=tail_best['family'], tail_ks=tail_best['ks'],
                tail_fit_quality=grade(tail_best['ks']),
                tail_params=json.dumps({k: float(f'{x:.6g}')
                                        for k, x in tail_best['params'].items()}),
                tail_loc=tail_best['loc'],
            )

        # Uniformity is judged above the spike when there is one, since a
        # random id is typically 0 whenever the flow has no such id at all.
        tv, tc = (vals[1:], counts[1:]) if spike >= SPIKE_FRAC else (vals, counts)
        if tc.sum() >= MIN_NOISE_ROWS:
            unif = uniform_ks(tv, tc)
            row['uniform_ks'] = unif

    # ---- what kind of feature is this? ----
    ks_candidates = [r['ks'] for r in (best, tail_best) if r is not None]
    kind, reason = decide_kind(numeric, len(vals),
                               min(ks_candidates) if ks_candidates else None,
                               unif, low_card, max_categories)
    row.update(kind=kind, reason=reason)
    if kind == 'numeric' and fits:
        plot = {'name': name, 'vals': vals, 'counts': counts, 'fits': fits[:3]}

    row['suggested'] = suggest(kind, best, spike, tail_best)
    for r in fits_rows:
        r.pop('_t', None)
        r['params'] = json.dumps(r['params'])
    return row, fits_rows, plot


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

FIT_COLORS = ['#257de0', '#f47230', '#00b894']
INK, INK_2 = '#191919', '#666666'


def plot_dataset(title, payloads, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fams = {f.name: f for f in FAMILIES}
    ncol = 4
    nrow = int(np.ceil(len(payloads) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.1 * nrow),
                             squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)

    for ax, p in zip(axes.flat, payloads):
        ax.set_visible(True)
        vals, counts = p['vals'], p['counts']
        loc = vals[0]
        ecdf = np.cumsum(counts) / counts.sum()
        # x axis: distance above the minimum, log1p-scaled so 0 is drawable
        ax.step(vals - loc, ecdf, where='post', color=INK, lw=2.2,
                label='empirical')
        hi = vals[-1] - loc
        grid = np.unique(np.concatenate([[0], np.geomspace(1e-2, max(hi, 1e-2), 400)]))
        for r, c in zip(p['fits'], FIT_COLORS):
            fam = fams[r['family']]
            t = r['_t']
            with np.errstate(all='ignore'):
                y = fam.cdf(grid + loc - r['loc'], t)
            ax.plot(grid, y, color=c, lw=1.6,
                    label=f"{r['family']}  KS={r['ks']:.3f}")
        ax.set_xscale('symlog', linthresh=1)
        ax.set_xlim(0, max(hi, 1))
        ax.set_ylim(0, 1.02)
        ax.set_title(p['name'], fontsize=10, color=INK, loc='left')
        ax.tick_params(colors=INK_2, labelsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#cccccc')
        ax.grid(True, color='#eeeeee', lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7.5, frameon=False, loc='best',
                  labelcolor=INK_2)

    fig.suptitle(f'{title}: empirical CDF vs. three best fits '
                 f'(x = value minus feature minimum, log scale above 1)',
                 fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110, facecolor='white')
    plt.close(fig)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

SUMMARY_COLS = ['feature', 'kind', 'reason', 'n_unique', 'min', 'median', 'p99', 'max',
                'zero_frac', 'best_fit', 'ks', 'fit_quality', 'runner_up',
                'tail_best_fit', 'tail_ks', 'uniform_ks', 'suggested']


def fmt_table(df):
    cols = [c for c in SUMMARY_COLS if c in df.columns]
    return df[cols].to_string(
        index=False, na_rep='',
        float_format=lambda x: f'{x:.3g}')


def analyze_dataset(key, args):
    edge_info, feats = pp.load_dataset(key, nrows=args.nrows)
    note = ''
    if args.benign_only:
        keep = (edge_info[pp.LABEL] == 'Benign').to_numpy()
        feats = feats[keep]
        note = f' (benign only: {keep.sum():,} of {len(keep):,} flows)'
    print(f'[{key}] analysing {feats.shape[1]} features over {len(feats):,} flows{note}')

    rows, fit_rows, payloads = [], [], []
    for name in feats.columns:
        row, fr, plot = analyze_column(name, feats[name], args.max_cells,
                                       args.low_card, args.max_categories)
        rows.append(row)
        fit_rows.extend(fr)
        if plot is not None:
            payloads.append(plot)
        print(f"  {name:32s} {row['kind']:11s} "
              f"{row.get('best_fit', ''):13s} "
              f"{'KS=%.3f' % row['ks'] if 'ks' in row else ''}")

    summary = pd.DataFrame(rows)
    fits = pd.DataFrame(fit_rows)
    full = pp.DATASETS[key]
    summary.to_csv(os.path.join(args.out, f'{full}_summary.csv'), index=False)
    if len(fits):
        fits.to_csv(os.path.join(args.out, f'{full}_fits.csv'), index=False)
    if payloads and not args.no_plots:
        try:
            plot_dataset(full, payloads, os.path.join(args.out, f'{full}_cdfs.png'))
        except ImportError:
            print('  matplotlib not installed, skipping plots')
    return full, summary, note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    ap.add_argument('datasets', nargs='*', default=list(pp.DATASETS),
                    help=f'which datasets (default: all of {list(pp.DATASETS)})')
    ap.add_argument('--home', default=None, help='override the dataset root dir')
    ap.add_argument('--out', default='feature_fits')
    ap.add_argument('--nrows', type=int, default=None,
                    help='only read the first N rows of each CSV')
    ap.add_argument('--benign-only', action='store_true',
                    help='fit on benign flows only')
    ap.add_argument('--max-cells', type=int, default=2000,
                    help='max number of likelihood cells per feature')
    ap.add_argument('--low-card', type=int, default=LOW_CARD,
                    help='columns with at most this many values are categorical')
    ap.add_argument('--max-categories', type=int, default=MAX_CATEGORIES,
                    help='most distinct values a poorly-fit column may have '
                         'and still be called categorical')
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()

    if args.home:
        pp.HOME = args.home
    os.makedirs(args.out, exist_ok=True)
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    sections = []
    for key in args.datasets:
        full, summary, note = analyze_dataset(key, args)
        table = fmt_table(summary)
        kinds = summary['kind'].value_counts().to_dict()
        sections.append(f'## {full}{note}\n\n{kinds}\n\n```\n{table}\n```\n')
        print(f'\n{full}{note}\n{table}\n')

    with open(os.path.join(args.out, 'summary.md'), 'w') as f:
        f.write('# Feature distribution fits\n\n'
                'ks = max gap between empirical and fitted CDF '
                f'(< {KS_GOOD} good, < {KS_OK} ok, else poor). '
                '"tail" columns are the fit to everything above the minimum, '
                f'reported when at least {SPIKE_FRAC:.0%} of flows sit on the minimum.\n\n')
        f.write('\n'.join(sections))
    print(f'Wrote results to {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
