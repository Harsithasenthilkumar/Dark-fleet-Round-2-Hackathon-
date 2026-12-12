#!/usr/bin/env python
"""Dark Fleet: sequence model with pseudo-labels from the UNLABELLED test-sea ships (domain adaptation).

Round 1 (per fold k): a model trained on the train folds predicts the 25,000 unlabelled Bay-of-Bengal ships
  (or is loaded from an earlier seq_model.py run with --round1_models, which skips the training).
Round 2 (per fold k): a fresh model is trained on the same train folds PLUS all unlabelled ships with SOFT
  targets: fold k's sequence model blended (log space) with fold k's LightGBM (--ext), at loss weight --pw. Fold k's pseudo-labels come only from fold k's model,
  so the out-of-fold scores stay honest. The test ships are never pseudo-labelled.

    python seq_pseudo.py --data DATA --folds folds.csv --out out_pl --round1_models /content/out_seq_v2_s1 \
        --cache /content/out_seq_v2_s1/cache_None.npz --ext un_gbdt_folds.npz

Outputs: train_pred_seqpl.npy, test_pred_seqpl.npy (round 2), train_ids.txt, test_ids.txt, classes.json,
         pseudo_counts.json, log.txt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from seq_model import Net, Tracks, _obj, collate, derive, load_split, log, predict, static_table


class WTracks(torch.utils.data.Dataset):
    """Tracks with a soft target vector and a per-sample loss weight."""

    def __init__(self, base, T, w):
        self.base, self.T, self.w = base, T, w

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, st, _ = self.base[i]
        return x, st, 0, self.T[i], self.w[i]


def wcollate(batch):
    x, m, st, _ = collate([b[:3] for b in batch])
    T = torch.from_numpy(np.stack([b[3] for b in batch]).astype(np.float32))
    return x, m, st, T, torch.tensor([b[4] for b in batch], dtype=torch.float32)


def train_model(seqs, stat, T, w, mu, sd, a, dev, C, ncls, cw, seed, val_loader, yval, lp, tag):
    torch.manual_seed(seed)
    ds = WTracks(Tracks(seqs, stat, np.zeros(len(seqs), int), mu, sd, True, a.max_len, seed), T, w)
    tl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=wcollate,
                                     drop_last=True, persistent_workers=a.workers > 0)
    model = Net(C, stat.shape[1], ncls).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, m, st, TT, ww in tl:
            x, m, st, TT, ww = x.to(dev), m.to(dev), st.to(dev), TT.to(dev), ww.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                out = model(x, m, st).float()
            per = -(TT * cw * F.log_softmax(out, 1)).sum(1)
            loss = (per * ww).sum() / ww.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss ({tag}, epoch {ep + 1})')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == a.epochs - 1:
            pv = predict(model, val_loader, dev)
            log(f'{tag} epoch {ep + 1}: loss {tot / len(tl):.4f}  val macro-F1 {f1_score(yval, pv.argmax(1), average="macro"):.4f}', lp)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None, help='cache_*.npz from a seq_model.py run (train+test ping arrays)')
    ap.add_argument('--round1_models', default=None, help='folder with model_fold{k}.pt from a seq_model.py run (same version)')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--teacher', default=None, help='un_pred_round2.npz from an earlier seq_pseudo run: per-fold sequence teacher (replaces round 1)')
    ap.add_argument('--ext', default=None, help='un_gbdt_folds.npz: per-fold GBDT probabilities for the unlabelled ships')
    ap.add_argument('--ext_w', type=float, default=0.6, help='weight of the GBDT in the (log-space) pseudo-label ensemble')
    ap.add_argument('--un_max', type=int, default=12000, help='unlabelled ships used per fold (random subset; keeps runtime down)')
    ap.add_argument('--pw', type=float, default=0.4, help='loss weight of a pseudo-labelled ship (soft labels, all ships)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lp = f'{a.out}/log.txt'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f'device {dev}; args {vars(a)}', lp)

    cache = a.cache or f'{a.out}/cache_{a.limit}.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        tr_ids, tr_seqs, te_ids, te_seqs = z['tr_ids'], list(z['tr_seqs']), z['te_ids'], list(z['te_seqs'])
        log(f'loaded {cache}', lp)
    else:
        tr_ids, tr_seqs = load_split(a.data, 'train', a.limit)
        te_ids, te_seqs = load_split(a.data, 'test', a.limit)
        np.savez(cache, tr_ids=tr_ids, tr_seqs=_obj(tr_seqs), te_ids=te_ids, te_seqs=_obj(te_seqs))
        log('built train/test ping arrays', lp)
    ucache = f'{a.out}/cache_unlabelled_{a.limit}.npz'
    if os.path.exists(ucache):
        z = np.load(ucache, allow_pickle=True)
        un_ids, un_seqs = z['ids'], list(z['seqs'])
    else:
        un_ids, un_seqs = load_split(a.data, 'unlabelled', a.limit)
        np.savez(ucache, ids=un_ids, seqs=_obj(un_seqs))
    log(f'unlabelled ships: {len(un_ids)}', lp)

    classes = sorted(pd.read_csv(f'{a.data}/train_labels.csv').label.unique())
    lab = pd.read_csv(f'{a.data}/train_labels.csv').set_index('ship_id').label.reindex(tr_ids)
    if lab.isna().any():
        raise ValueError('train ships without labels')
    y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy()
    fo = pd.read_csv(a.folds).set_index('ship_id').fold.reindex(tr_ids)
    if fo.isna().any():
        raise ValueError('ships missing from folds file')
    fo = fo.to_numpy().astype(int)

    # identical scaling to seq_model.py (so its saved fold models can be reused for round 1)
    st_tr, st_te, st_un = static_table(a.data, tr_ids), static_table(a.data, te_ids), static_table(a.data, un_ids)
    smu, ssd = st_tr.mean(0), np.maximum(st_tr.std(0), 0.05)
    st_tr, st_te, st_un = (st_tr - smu) / ssd, (st_te - smu) / ssd, (st_un - smu) / ssd
    sample = np.concatenate([derive(s) for s in tr_seqs[:: max(1, len(tr_seqs) // 3000)]])
    mu, sd = np.nanmean(sample, 0), np.maximum(np.nanstd(sample, 0), 0.05)
    C, K = sample.shape[1], len(classes)
    cnt = np.bincount(y, minlength=K).astype(float)
    cw = torch.tensor((cnt.sum() / (K * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32, device=dev)

    onehot = lambda yy: (np.eye(K, dtype=np.float32)[yy] * 0.9 + 0.1 / K)
    ext = None
    if a.ext:
        z = np.load(a.ext, allow_pickle=True)
        if list(z['classes']) != classes:
            raise ValueError('class order in --ext differs')
        pos = pd.Series(np.arange(len(z['ids'])), index=z['ids']).reindex(un_ids)
        if pos.isna().any():
            raise ValueError('unlabelled ships missing from --ext')
        ext = z['probs'][:, pos.to_numpy().astype(int)]
        log(f'ensemble pseudo-labels: GBDT weight {a.ext_w}', lp)
    ev = lambda seqs, st: torch.utils.data.DataLoader(Tracks(seqs, st, None, mu, sd, False, a.max_len),
                                                      batch_size=a.bs, num_workers=a.workers, collate_fn=collate)
    te_loader, un_loader = ev(te_seqs, st_te), ev(un_seqs, st_un)
    ho = np.flatnonzero(fo == -1)
    ho_loader = ev([tr_seqs[i] for i in ho], st_tr[ho])

    teacher = None
    if a.teacher:
        z = np.load(a.teacher, allow_pickle=True)
        pos = pd.Series(np.arange(len(z['ids'])), index=z['ids']).reindex(un_ids)
        if pos.isna().any():
            raise ValueError('unlabelled ships missing from --teacher')
        teacher = z['probs'][:, pos.to_numpy().astype(int)]
        log('sequence teacher loaded from an earlier pseudo-label round', lp)
    train_pred = np.zeros((len(tr_ids), K), np.float32)
    test_pred = np.zeros((len(te_ids), K), np.float32)
    un_out = np.zeros((5, len(un_ids), K), np.float32)
    counts = {}
    for k in range(5):
        tri, vai = np.flatnonzero((fo >= 0) & (fo != k)), np.flatnonzero(fo == k)
        vl = ev([tr_seqs[i] for i in vai], st_tr[vai])
        # round 1
        if teacher is not None:
            pu = teacher[k]
            log(f'fold {k}: using earlier-round teacher', lp)
        elif a.round1_models:
            m1 = Net(C, st_tr.shape[1], K).to(dev)
            m1.load_state_dict(torch.load(f'{a.round1_models}/model_fold{k}.pt', map_location=dev))
            pv = predict(m1, vl, dev)
            log(f'fold {k} round-1 model loaded: val macro-F1 {f1_score(y[vai], pv.argmax(1), average="macro"):.4f}', lp)
        else:
            m1 = train_model([tr_seqs[i] for i in tri], st_tr[tri], onehot(y[tri]), np.ones(len(tri), np.float32), mu, sd, a, dev,
                             C, K, cw, a.seed * 100 + k, vl, y[vai], lp, f'fold {k} round 1')
        if teacher is None:
            pu = predict(m1, un_loader, dev)
        if ext is not None:
            lq = (1 - a.ext_w) * np.log(np.clip(pu, 1e-6, 1)) + a.ext_w * np.log(np.clip(ext[k], 1e-6, 1))
            pu = np.exp(lq - lq.max(1, keepdims=True))
            pu /= pu.sum(1, keepdims=True)
        counts[k] = {classes[c]: round(float(pu[:, c].sum()), 1) for c in range(K)}
        log(f'fold {k}: soft pseudo-labels for {len(pu)} unlabelled ships; top expected classes '
            f'{sorted(counts[k].items(), key=lambda t: -t[1])[:4]}', lp)
        # round 2: train folds (smoothed one-hot) + unlabelled ships (soft targets, weight pw)
        sel = np.random.default_rng(a.seed + k).permutation(len(un_seqs))[:a.un_max]
        seqs = [tr_seqs[i] for i in tri] + [un_seqs[i] for i in sel]
        stat = np.concatenate([st_tr[tri], st_un[sel]])
        TT = np.concatenate([onehot(y[tri]), pu[sel].astype(np.float32)])
        ww = np.concatenate([np.ones(len(tri)), np.full(len(sel), a.pw)]).astype(np.float32)
        m2 = train_model(seqs, stat, TT, ww, mu, sd, a, dev, C, K, cw, a.seed * 100 + 50 + k, vl, y[vai], lp, f'fold {k} round 2')
        train_pred[vai] = predict(m2, vl, dev)
        if len(ho):
            train_pred[ho] += predict(m2, ho_loader, dev) / 5
        test_pred += predict(m2, te_loader, dev) / 5
        un_out[k] = predict(m2, un_loader, dev)
        torch.save(m2.state_dict(), f'{a.out}/model_pl_fold{k}.pt')

    cv = fo >= 0
    log(f'round-2 CV macro-F1 {f1_score(y[cv], train_pred[cv].argmax(1), average="macro"):.4f}', lp)
    if len(ho):
        log(f'round-2 holdout macro-F1 {f1_score(y[ho], train_pred[ho].argmax(1), average="macro"):.4f}', lp)
    np.save(f'{a.out}/train_pred_seqpl.npy', train_pred)
    np.save(f'{a.out}/test_pred_seqpl.npy', test_pred)
    np.savetxt(f'{a.out}/train_ids.txt', tr_ids, fmt='%s')
    np.savetxt(f'{a.out}/test_ids.txt', te_ids, fmt='%s')
    json.dump(classes, open(f'{a.out}/classes.json', 'w'))
    json.dump(counts, open(f'{a.out}/pseudo_counts.json', 'w'), indent=1)
    np.savez(f'{a.out}/un_pred_round2.npz', ids=un_ids, probs=un_out, classes=np.array(classes))
    log('done', lp)


if __name__ == '__main__':
    main()
