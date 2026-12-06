import glob
import ipaddress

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

def load_dataset(name):
    # Thank you, U Queensland, for your consistant naming conventions
    full_name = DATASETS[name]
    filename = f'{HOME}/{full_name}/data/{full_name}.csv'

    df = pd.read_csv(filename)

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

out = load_dataset('botnet')
print(out)