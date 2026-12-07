import glob
import ipaddress

import numpy as np
import pandas as pd

# Dir names
HOME = '/raid1_12tb/datasets/NetFlows'
DATASETS = {
    'unsw': 'NF-UNSW-NB15-v3',
    'botnet': 'NF-BoT-IoT-v3',
    'iot': 'NF-ToN-IoT-v3',
    'cic': 'NF-CICIDS2018-v3'
}

# Datasets all have same labels for these things
SRC = 'IPV4_SRC_ADDR'
DST = 'IPV4_DST_ADDR'
ST = 'FLOW_START_MILLISECONDS'
EN = 'FLOW_END_MILLISECONDS'

# Src is always(?) ephemeral port (random number) so ignore it
SRC_PORT = 'L4_SRC_PORT'
DST_PORT = 'L4_DST_PORT'

# There is also one called "label" but it's just 0 if attack is "Benign", 1 otherwise
LABEL = 'Attack'

# Everything in `SPECIAL` is edge data (e.g. indices & timecodes)
# That, in addition to some useless columns will be dropped from the
# full edge feature matrix.
SPECIAL = [SRC,DST,ST,EN,LABEL]
TO_DROP = [s for s in SPECIAL] + [SRC_PORT,"Label"]

def is_noise(s):
    ip = ipaddress.ip_address(s)   # raises ValueError on non-IP strings
    return (ip.is_loopback or ip.is_link_local or ip.is_multicast
            or ip.is_unspecified or ip.is_reserved)

def load_dataset(name, nrows=None):
    # Thank you, U Queensland, for your consistant naming conventions
    full_name = DATASETS[name]
    filename = f'{HOME}/{full_name}/data/{full_name}.csv'

    df = pd.read_csv(filename, nrows=nrows)

    # Classify each distinct IP once, then map back onto the rows
    ips = set(df[SRC].dropna().unique()) | set(df[DST].dropna().unique())
    noise = {ip for ip in ips if is_noise(ip)}

    # Clean up based on IP info
    drop = df[SRC].isin(noise) | df[DST].isin(noise)
    print(f'{name}: dropping {drop.sum():,} of {len(df):,} flows')
    print(df.loc[drop, LABEL].value_counts().to_string())
    df = df[~drop].reset_index(drop=True)

    edge_info = df[SPECIAL]
    edge_feats = df.drop(columns=TO_DROP)

    print(f'''
###############################
#  Initial cleanup complete.  #
###############################

{full_name} dataset loaded and cleaned.
    {len(ips)} nodes
    {len(df)} edges
    {len(edge_feats.columns)} edge features
    ''')

    return edge_info, edge_feats

# ======================================================================
# ***    WARNING   ***
# *** AI GENERATED ***   everything from here down to the END marker
# ======================================================================
#
# Feature encoding. Every edge feature has one hand-assigned type:
#
#   'categorical'  stored one-hot. The MAX_CATEGORIES most frequent values
#                  in the training rows get a column each, everything else
#                  (rare values, values never seen in training) shares one
#                  '<name>=other' column.
#   'numeric'      stored as is.
#   'exponential'  stored as log1p(value). NaN and +-inf become 0 first, and
#                  negative values are clipped to 0.
#   'exception'    needs its own preprocessing, see EXCEPTIONS below.
#
# The types were assigned by looking at the per-dataset statistics from
# analyze_features.py (value counts, ranges, quantiles) for all four
# datasets. The same schema is used for all four, but nothing else is
# shared: one-hot vocabularies come from each dataset's own training rows.

FEATURE_TYPES = {
    # --- codes: a small set of unordered values ---
    'PROTOCOL':             'categorical',  # 3-4 values (255 in UNSW)
    'DNS_QUERY_TYPE':       'categorical',  # 8-20 values
    'FTP_COMMAND_RET_CODE': 'categorical',  # 5-17 values, constant in CIC
    DST_PORT:               'categorical',  # 65k values: only the most common
                                            # ports get a column, rest 'other'

    # --- bounded, roughly linear ---
    'MIN_TTL': 'numeric',                   # 0-255, clustered at 64/128/255
    'MAX_TTL': 'numeric',

    # --- nonnegative, spanning orders of magnitude (often 0 + long tail) ---
    'IN_BYTES':                    'exponential',
    'IN_PKTS':                     'exponential',
    'OUT_BYTES':                   'exponential',
    'OUT_PKTS':                    'exponential',
    'FLOW_DURATION_MILLISECONDS':  'exponential',
    'DURATION_IN':                 'exponential',
    'DURATION_OUT':                'exponential',
    'LONGEST_FLOW_PKT':            'exponential',   # 28 .. 65k
    'SHORTEST_FLOW_PKT':           'exponential',
    'MIN_IP_PKT_LEN':              'exponential',
    'SRC_TO_DST_SECOND_BYTES':     'exponential',   # has inf/NaN in BoT, UNSW
    'DST_TO_SRC_SECOND_BYTES':     'exponential',   # has inf/NaN in BoT, UNSW
    'RETRANSMITTED_IN_BYTES':      'exponential',
    'RETRANSMITTED_IN_PKTS':       'exponential',
    'RETRANSMITTED_OUT_BYTES':     'exponential',
    'RETRANSMITTED_OUT_PKTS':      'exponential',
    'SRC_TO_DST_AVG_THROUGHPUT':   'exponential',
    'DST_TO_SRC_AVG_THROUGHPUT':   'exponential',
    'NUM_PKTS_UP_TO_128_BYTES':    'exponential',
    'NUM_PKTS_128_TO_256_BYTES':   'exponential',
    'NUM_PKTS_256_TO_512_BYTES':   'exponential',
    'NUM_PKTS_512_TO_1024_BYTES':  'exponential',
    'NUM_PKTS_1024_TO_1514_BYTES': 'exponential',
    'TCP_WIN_MAX_IN':              'exponential',   # 0-65535, spikes at
    'TCP_WIN_MAX_OUT':             'exponential',   # 512, 1024, 8192, 29200..
    'DNS_TTL_ANSWER':              'exponential',   # up to 4.3e9
    'SRC_TO_DST_IAT_MIN':          'exponential',
    'SRC_TO_DST_IAT_MAX':          'exponential',
    'SRC_TO_DST_IAT_AVG':          'exponential',
    'SRC_TO_DST_IAT_STDDEV':       'exponential',
    'DST_TO_SRC_IAT_MIN':          'exponential',
    'DST_TO_SRC_IAT_MAX':          'exponential',
    'DST_TO_SRC_IAT_AVG':          'exponential',
    'DST_TO_SRC_IAT_STDDEV':       'exponential',

    # --- need special handling, see EXCEPTIONS ---
    'L7_PROTO':         'exception',
    'TCP_FLAGS':        'exception',
    'CLIENT_TCP_FLAGS': 'exception',
    'SERVER_TCP_FLAGS': 'exception',
    'ICMP_TYPE':        'exception',
    'ICMP_IPV4_TYPE':   'exception',
    'DNS_QUERY_ID':     'exception',
    'MAX_IP_PKT_LEN':   'exception',
}

MAX_CATEGORIES = 16     # one-hot columns per categorical feature, plus 'other'
ICMP = 1                # IP protocol number of ICMP

# Each handler takes the column name and the whole feature frame, and returns
# a list of (new_name, type, values) for the generic encoder to carry on
# with. An empty list drops the column.

def _l7_proto(name, feats):
    # nDPI id written as master.application (7.178 = application 178 over
    # HTTP), stored as a float, so e.g. 7.5 / 7.50 / 7.500 can no longer be
    # told apart. Keep the part before the point, which is unambiguous.
    return [(name, 'categorical', np.floor(feats[name].to_numpy(dtype=float)))]

def _tcp_flags(name, feats):
    # A bitmask of the flags seen in the flow, so 13-52 distinct combinations.
    # One 0/1 column per flag is exact and smaller than one-hot combinations.
    x = np.nan_to_num(feats[name].to_numpy(dtype=float)).astype(np.int64)
    bits = ['FIN', 'SYN', 'RST', 'PSH', 'ACK', 'URG', 'ECE', 'CWR']
    return [(f'{name}_{b}', 'numeric', (x >> i) & 1) for i, b in enumerate(bits)]

def _icmp(name, feats):
    # These two are nonzero on far more flows than there are ICMP flows (74%
    # of UNSW), and their values track RETRANSMITTED_IN_BYTES modulo 256, so
    # outside ICMP they look like spill-over from another field. Zero them
    # there. ICMP_TYPE is type * 256 + code, ICMP_IPV4_TYPE is the type.
    x = feats[name].to_numpy(dtype=float)
    x = np.where(feats['PROTOCOL'].to_numpy() == ICMP, x, 0)
    return [(name, 'categorical', x)]

def _drop(name, feats):
    # DNS_QUERY_ID: a random 16-bit transaction id, pure noise
    return []

def _max_ip_pkt_len(name, feats):
    # Every summary statistic matches LONGEST_FLOW_PKT in all four datasets.
    # Checked here row by row: dropped only if it really is a copy.
    if feats[name].equals(feats['LONGEST_FLOW_PKT']):
        print(f'  {name}: identical to LONGEST_FLOW_PKT, dropped')
        return []
    return [(name, 'exponential', feats[name].to_numpy(dtype=float))]

EXCEPTIONS = {
    'L7_PROTO':         _l7_proto,
    'TCP_FLAGS':        _tcp_flags,
    'CLIENT_TCP_FLAGS': _tcp_flags,
    'SERVER_TCP_FLAGS': _tcp_flags,
    'ICMP_TYPE':        _icmp,
    'ICMP_IPV4_TYPE':   _icmp,
    'DNS_QUERY_ID':     _drop,
    'MAX_IP_PKT_LEN':   _max_ip_pkt_len,
}

def encode_features(edge_feats, train_idx, max_categories=MAX_CATEGORIES):
    """
    Turn the raw edge feature frame into one float32 matrix according to
    FEATURE_TYPES.

    train_idx: positions of the training rows. Only used to pick which values
               of a categorical feature get their own one-hot column.

    Returns (X, names, encoding): the [E, F] matrix, the name of each of its
    columns, and a JSON-serialisable description of what was done.
    """
    unknown = [c for c in edge_feats.columns if c not in FEATURE_TYPES]
    if unknown:
        raise KeyError(f'No type assigned in FEATURE_TYPES for: {unknown}')

    # Resolve exceptions into plain (name, type, values) pieces
    pieces = []
    for col in edge_feats.columns:
        kind = FEATURE_TYPES[col]
        if kind == 'exception':
            pieces += [(col, *p) for p in EXCEPTIONS[col](col, edge_feats)]
        else:
            pieces.append((col, col, kind, edge_feats[col].to_numpy(dtype=float)))

    # Work out the layout first, so the matrix is allocated exactly once
    train_idx = np.asarray(train_idx)
    names, plan, encoding = [], [], {}
    for source, name, kind, values in pieces:
        entry = {'source': source, 'type': kind, 'first_column': len(names)}
        if kind == 'categorical':
            counts = pd.Series(values[train_idx]).value_counts()
            vocab = counts.index[:max_categories].tolist()
            entry['vocab'] = vocab
            entry['train_coverage'] = float(counts.iloc[:max_categories].sum()
                                            / max(len(train_idx), 1))
            names += [f'{name}={v:g}' for v in vocab] + [f'{name}=other']
        elif kind in ('numeric', 'exponential'):
            names.append(name)
        else:
            raise ValueError(f'Unknown type {kind!r} for {name}')
        entry['n_columns'] = len(names) - entry['first_column']
        encoding[name] = entry
        plan.append((name, kind, values, entry))

    n = len(edge_feats)
    print(f'Encoding {len(pieces)} features into {len(names)} columns '
          f'({n * len(names) * 4 / 2**30:.1f} GB as float32)')
    X = np.zeros((n, len(names)), dtype=np.float32)
    rows = np.arange(n)

    for name, kind, values, entry in plan:
        j = entry['first_column']
        if kind == 'categorical':
            # -1 (not in the vocabulary, or NaN) lands on the 'other' column
            codes = pd.Index(entry['vocab']).get_indexer(values)
            codes = np.where(codes < 0, len(entry['vocab']), codes)
            X[rows, j + codes] = 1.
            continue

        bad = ~np.isfinite(values)
        if bad.any():
            entry['n_nan_or_inf'] = int(bad.sum())
            print(f'  {name}: {bad.sum():,} NaN/inf values set to 0')
            values = np.where(bad, 0., values)
        if kind == 'exponential':
            values = np.log1p(np.clip(values, 0, None))
        X[:, j] = values

    return X, names, encoding

def split_rows(n, train_frac=0.85, val_frac=0.05, seed=0):
    """
    Random train / validation / test split of n rows. Whatever is left after
    train and validation is test. Returns three sorted position arrays.
    """
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    return (np.sort(order[:n_train]),
            np.sort(order[n_train:n_train + n_val]),
            np.sort(order[n_train + n_val:]))

def build_data(edge_info, X, names, splits=None):
    """
    Pack everything into one torch_geometric.data.Data object.

        edge_index  [2, E] long   src / dst node ids (one node per IP)
        ts          [E] long      flow start, milliseconds
        ts_end      [E] long      flow end, milliseconds
        edge_attr   [E, F] float  the encoded features
        y           [E] long      class of each flow, see label_names
        train_mask / val_mask / test_mask   [E] bool, if `splits` is given
        num_nodes, ips, label_names, edge_attr_names

    Load a saved one with torch.load(path, weights_only=False).
    """
    # Imported here so the rest of this file works without torch installed
    import torch
    from torch_geometric.data import Data

    # One node id per distinct IP, shared by the src and dst columns
    codes, ips = pd.factorize(pd.concat([edge_info[SRC], edge_info[DST]],
                                        ignore_index=True), sort=True)
    n = len(edge_info)
    edge_index = torch.from_numpy(np.stack([codes[:n], codes[n:]])).long()

    # Benign is class 0 when present, the attacks follow alphabetically
    labels = sorted(edge_info[LABEL].unique(), key=lambda a: (a != 'Benign', a))
    y = edge_info[LABEL].map({a: i for i, a in enumerate(labels)})

    data = Data(
        edge_index=edge_index,
        ts=torch.from_numpy(edge_info[ST].to_numpy(dtype=np.int64, copy=True)),
        ts_end=torch.from_numpy(edge_info[EN].to_numpy(dtype=np.int64, copy=True)),
        edge_attr=torch.from_numpy(X),
        y=torch.from_numpy(y.to_numpy(dtype=np.int64, copy=True)),
        num_nodes=len(ips),
    )
    data.ips = list(ips)
    data.label_names = labels
    data.edge_attr_names = list(names)

    if splits is not None:
        for key, idx in zip(('train_mask', 'val_mask', 'test_mask'), splits):
            mask = torch.zeros(n, dtype=torch.bool)
            mask[torch.from_numpy(idx)] = True
            data[key] = mask

    return data

def process_dataset(key, args):
    """Load, split, encode and pack one dataset. See `main`."""
    import json
    import os

    import torch

    edge_info, edge_feats = load_dataset(key, nrows=args.nrows)
    splits = split_rows(len(edge_feats), args.train_frac, args.val_frac,
                        args.seed)
    print('Random split: ' + ', '.join(
        f'{len(idx):,} {name}' for name, idx in zip(('train', 'val', 'test'), splits)))

    X, names, encoding = encode_features(edge_feats, splits[0],
                                         args.max_categories)
    del edge_feats

    print('\nCategorical features (share of training rows that got their '
          'own column rather than "other"):')
    for name, e in encoding.items():
        if e['type'] == 'categorical':
            print(f"  {name:22s} {len(e['vocab']):3d} values  "
                  f"{e['train_coverage']:.1%}")

    data = build_data(edge_info, X, names, splits)
    print(f'\n{data}')

    os.makedirs(args.out, exist_ok=True)
    name = DATASETS[key]
    torch.save(data, os.path.join(args.out, f'{name}.pt'))
    with open(os.path.join(args.out, f'{name}_encoding.json'), 'w') as f:
        json.dump(encoding, f, indent=1)
    print(f'Saved to {os.path.abspath(args.out)}')

    return data, encoding

def main():
    import argparse

    global HOME

    ap = argparse.ArgumentParser(
        description='Load a dataset, split it randomly into train / val / '
                    'test, encode the edge features according to '
                    'FEATURE_TYPES, and save one torch_geometric Data object.')
    ap.add_argument('dataset', choices=list(DATASETS) + ['all'],
                    help="one dataset, or 'all' to run every one in turn")
    ap.add_argument('--train-frac', type=float, default=0.85)
    ap.add_argument('--val-frac', type=float, default=0.05,
                    help='the rest after train and val is test')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-categories', type=int, default=MAX_CATEGORIES,
                    help='one-hot columns per categorical feature')
    ap.add_argument('--nrows', type=int, default=None,
                    help='only read the first N rows of the CSV (quick tests)')
    ap.add_argument('--home', default=None, help='override the dataset root dir')
    ap.add_argument('--out', default='data/',
                    help='directory to save the Data object and the '
                         'encoding description in (default: data/)')
    args = ap.parse_args()
    if args.home:
        HOME = args.home

    keys = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    out = None
    for i, key in enumerate(keys):
        if len(keys) > 1:
            print(f'\n===== [{i + 1}/{len(keys)}] {DATASETS[key]} =====')
        out = None    # let go of the previous dataset before loading the next
        out = process_dataset(key, args)

    # (data, encoding) of the last dataset processed
    return out

if __name__ == '__main__':
    main()

# ======================================================================
# *** END AI GENERATED ***
# ======================================================================
