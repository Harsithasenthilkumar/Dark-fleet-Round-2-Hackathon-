"""Blend all model outputs into the final submission.

Blend A (= v8): log-space weighted blend of [mean(seq1, seq2), pseudo-label seq, LightGBM, CatBoost]
                with the saved per-class offsets at half strength.
Blend B:        same plus the CNN+BiGRU model, its own weights, offsets at half strength.
v9 (final)    = 0.7 * A + 0.3 * B.  Then the identity-swap rule (ship reports two different lengths) is applied.

Weights and offsets were tuned on out-of-fold predictions (configs/*.json); see README.

    DF_DATA=/path/to/data python src/make_submission.py --models out --work work --final v9 --out submission.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='out', help='folder holding out_seq_s1, out_seq_s2, out_pl, out_gru, out_gbdt')
ap.add_argument('--work', default='work')
ap.add_argument('--configs', default='configs')
ap.add_argument('--final', default='v9', choices=['v9', 'v8'])
ap.add_argument('--out', default='submission.csv')
a = ap.parse_args()
D = os.environ.get('DF_DATA', 'data')
tids = pd.read_csv(f'{D}/sample_submission.csv').id.values


def load(sub, name):
    p = f'{a.models}/{sub}'
    ids = np.loadtxt(f'{p}/test_ids.txt', dtype=str)
    x = pd.DataFrame(np.load(f'{p}/test_pred_{name}.npy'), index=ids).reindex(tids).to_numpy()
    if not np.isfinite(x).all():
        raise ValueError(f'{sub}: missing or non-finite test predictions')
    return np.log(np.clip(x, 1e-6, 1))


classes = json.load(open(f'{a.models}/out_seq_s1/classes.json'))
M = {'seq': (load('out_seq_s1', 'seq') + load('out_seq_s2', 'seq')) / 2, 'pl': load('out_pl', 'seqpl'),
     'lgb': load('out_gbdt', 'lgb'), 'cat': load('out_gbdt', 'cat')}


def blend(cfg, extra):
    prm = json.load(open(f'{a.configs}/{cfg}'))
    src = {**M, **extra}
    return sum(w * src[k] for k, w in prm['weights'].items() if w) + 0.5 * np.array(prm['offsets'])


LA = blend('blend_a_params.json', {})
L = LA if a.final == 'v8' else 0.7 * LA + 0.3 * blend('blend_b_params.json', {'rnn': load('out_gru', 'seq')})
pred = np.array(classes)[L.argmax(1)]
ex = pd.read_parquet(f'{a.work}/extra_test.parquet').reindex(tids)
pred[(ex.x_len_chg > 0).values] = 'identity_swap'
sub = pd.DataFrame({'id': tids, 'label': pred})
if len(sub) != len(tids) or sub.label.isna().any():
    raise ValueError('bad submission')
sub.to_csv(a.out, index=False)
print('wrote', a.out, sub.label.value_counts().head(5).to_dict())
