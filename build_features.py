"""Build per-ship features for train / test / unlabelled.

    DF_DATA=/path/to/data python src/build_features.py --out work
Writes work/feats_v2_{split}.parquet (LightGBM/CatBoost input) and work/extra_test.parquet (identity-swap rule).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extra_features as ef  # noqa: E402
import features as fe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='work')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for split in ['train', 'test', 'unlabelled']:
    f = fe.build_split(split)
    f.to_parquet(f'{a.out}/feats_v2_{split}.parquet')
    print(split, f.shape, flush=True)
ef.extra_features('test').to_parquet(f'{a.out}/extra_test.parquet')
print('done')
