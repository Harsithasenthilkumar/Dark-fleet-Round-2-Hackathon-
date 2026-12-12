"""Frozen validation split (already saved as configs/folds.csv; this shows how it was made).
15% untouched holdout (fold -1) + 5 StratifiedGroupKFold folds; ships that meet (close pairs) share a group."""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fe
D = os.environ.get('DF_DATA', 'data')
ids = np.sort(pd.read_parquet(f'{D}/train_pings.parquet', columns=['ship_id']).ship_id.unique())
pr = fe.close_pairs('train'); pr = pr[pr.n05 >= 2]
parent = {}
def find(x):
    while parent.get(x, x) != x:
        parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
    return x
for a, b in zip(pr.ship_id_x, pr.ship_id_y):
    parent[find(a)] = find(b)
grp = pd.Series([find(i) for i in ids], index=ids)
lab = pd.read_csv(f'{D}/train_labels.csv').set_index('ship_id').label.reindex(ids)
ho = next(StratifiedGroupKFold(7, shuffle=True, random_state=2026).split(ids, lab, grp))[1]
fold = pd.Series(-1, index=ids); rest = np.setdiff1d(np.arange(len(ids)), ho)
for k, (_, v) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(rest, lab.iloc[rest], grp.iloc[rest])):
    fold.iloc[rest[v]] = k
pd.DataFrame({'ship_id': ids, 'fold': fold.values, 'group': grp.values}).to_csv('configs/folds_rebuilt.csv', index=False)
