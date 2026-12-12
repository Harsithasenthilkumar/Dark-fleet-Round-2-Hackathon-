#!/usr/bin/env python
"""Dark Fleet (Hack4Hack Round 2): 1D-CNN sequence model over each ship's pings.

Run (GPU recommended):
    python seq_model.py --data /path/to/dark-fleet-data --folds folds.csv --out out_seq

Smoke test (CPU, a few minutes):
    python seq_model.py --data ... --folds folds.csv --out smoke --limit 1500 --epochs 1

Design choices (see README):
  * no absolute lat/lon is fed to the network (train and test are different seas);
  * every per-ping channel is location-invariant: time gaps, speed, turning, nav status,
    depth / shore / port / protected-zone distances, and nearest-other-ship context;
  * training-time augmentation drops random pings and whole chunks so train tracks look like
    the sparser, gappier test-sea tracks;
  * folds come from folds.csv (frozen, pair-aware); fold == -1 is the untouched holdout.

Outputs in --out:
  train_pred_seq.npy  (n_train x 18): out-of-fold probabilities for CV rows, fold-model average for holdout rows
  test_pred_seq.npy   (n_test x 18):  average of the 5 fold models
  train_ids.txt, test_ids.txt, classes.json, log.txt
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.path import Path
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score

KM = 111.0
NAV_CODES = [0, 1, 2, 3, 5, 7]
VTYPES = ['bunker', 'cargo', 'fishing', 'reefer', 'research', 'tanker', 'tug']
RAW = ['ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'nav_status', 'draught', 'sat', 'rssi', 'classB',
       'is_night', 'depth_m', 'dist_shore_km', 'port_km', 'zone_km', 'L', 'nn_km', 'nn_sog', 'nn_n2']
R = {c: i for i, c in enumerate(RAW)}
CHANNELS_V1 = False  # True = the original 36-channel inputs (first sequence run), set by --channels v1


def log(msg, path):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


# ----------------------------------------------------------------------------- geometry
def zone_distance_km(lon, lat, data, region):
    z = pd.read_csv(f'{data}/protected_zones.csv')
    z = z[z.region == region].sort_values(['zone_id', 'vertex'])
    if z.empty:
        raise ValueError(f'no protected zones for {region}')
    paths, edges = [], []
    for _, g in z.groupby('zone_id'):
        v = g[['lon', 'lat']].to_numpy()
        paths.append(Path(v))
        closed = np.vstack([v, v[:1]])
        for a, b in zip(closed[:-1], closed[1:]):
            edges.append(a + np.linspace(0, 1, 20)[:, None] * (b - a))
    edges = np.vstack(edges)
    c = np.cos(np.deg2rad(np.nanmedian(lat)))
    d, _ = cKDTree(np.c_[edges[:, 0] * c, edges[:, 1]]).query(np.c_[lon * c, lat])
    d = d * KM
    for pth in paths:
        d[pth.contains_points(np.c_[lon, lat])] = 0.0
    return d


def port_distance_km(lon, lat, data, region):
    ports = pd.read_csv(f'{data}/ports.csv')
    ports = ports[ports.region == region]
    if ports.empty:
        raise ValueError(f'no ports for {region}')
    c = np.cos(np.deg2rad(np.nanmedian(lat)))
    d, _ = cKDTree(np.c_[ports.lon.to_numpy() * c, ports.lat.to_numpy()]).query(np.c_[lon * c, lat])
    return d * KM


def neighbour_features(p, tb=900):
    """Per ping: distance (km) to nearest other ship in the same 15-min slot, its speed, ships within 2 km."""
    b = (p.ts.to_numpy() // tb)
    key = pd.DataFrame({'ship_id': p.ship_id.to_numpy(), 'b': b})
    bp = p.assign(b=b).groupby(['ship_id', 'b'], sort=False).agg(lat=('lat', 'mean'), lon=('lon', 'mean'),
                                                                 sog=('sog', 'mean')).reset_index()
    nn_km = np.full(len(bp), 50.0)
    nn_sog = np.zeros(len(bp))
    n2 = np.zeros(len(bp))
    order = np.argsort(bp.b.to_numpy(), kind='mergesort')
    bs = bp.b.to_numpy()[order]
    cuts = np.flatnonzero(np.diff(bs)) + 1
    lat, lon, sog = bp.lat.to_numpy(), bp.lon.to_numpy(), bp.sog.to_numpy()
    c = np.cos(np.deg2rad(np.nanmedian(lat)))
    for idx in np.split(order, cuts):
        if len(idx) < 2:
            continue
        pts = np.c_[lon[idx] * c, lat[idx]]
        tree = cKDTree(pts)
        d, j = tree.query(pts, k=2)
        nn_km[idx] = np.minimum(d[:, 1] * KM, 50.0)
        nn_sog[idx] = sog[idx][j[:, 1]]
        n2[idx] = tree.query_ball_point(pts, r=2 / KM, return_length=True) - 1
    bp['nn_km'], bp['nn_sog'], bp['nn_n2'] = nn_km, nn_sog, n2
    m = key.merge(bp[['ship_id', 'b', 'nn_km', 'nn_sog', 'nn_n2']], on=['ship_id', 'b'], how='left')
    if len(m) != len(p):
        raise RuntimeError('neighbour merge changed row count')
    return m[['nn_km', 'nn_sog', 'nn_n2']].to_numpy()


# ----------------------------------------------------------------------------- data
def load_split(data, split, limit=None):
    region = 'AS' if split == 'train' else 'BB'
    cols = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'nav_status', 'draught', 'receiver',
            'rssi', 'ais_class', 'is_night', 'depth_m', 'dist_shore_km', 'dim_bow', 'dim_stern']
    p = pd.read_parquet(f'{data}/{split}_pings.parquet', columns=cols)
    if limit:
        keep = np.sort(p.ship_id.unique())[:limit]
        p = p[p.ship_id.isin(keep)]
    p = p.drop_duplicates().sort_values(['ship_id', 'ts'], kind='mergesort').reset_index(drop=True)
    p['heading'] = p.heading.where(p.heading != 511).astype(float)
    p['rot'] = p.rot.where(p.rot != -128).astype(float)
    p['sat'] = p.receiver.eq('S').astype(float)
    p['classB'] = p.ais_class.eq('B').astype(float)
    p['L'] = p.dim_bow + p.dim_stern
    p['port_km'] = port_distance_km(p.lon.to_numpy(), p.lat.to_numpy(), data, region)
    p['zone_km'] = zone_distance_km(p.lon.to_numpy(), p.lat.to_numpy(), data, region)
    p[['nn_km', 'nn_sog', 'nn_n2']] = neighbour_features(p)
    arr = p[RAW].to_numpy(dtype=np.float64)
    starts = np.flatnonzero(p.ship_id.ne(p.ship_id.shift()).to_numpy())
    ids = p.ship_id.to_numpy()[starts]
    seqs = np.split(arr, starts[1:])
    return ids, seqs


def static_table(data, ids):
    v = pd.read_csv(f'{data}/vessels.csv').set_index('ship_id').reindex(ids)
    rh = pd.read_csv(f'{data}/registry_history.csv')
    chg = pd.crosstab(rh.ship_id, rh.field).reindex(ids).fillna(0)
    li = pd.read_csv(f'{data}/licences.csv').groupby('ship_id').size().reindex(ids).fillna(0)
    pc = pd.read_csv(f'{data}/port_calls.csv').groupby('ship_id').size().reindex(ids).fillna(0)
    fleet = pd.read_csv(f'{data}/vessels.csv').owner_id.value_counts()
    cols = [(v.vessel_type == t).astype(float).to_numpy() for t in VTYPES]
    cols += [np.log1p(v.length_m.fillna(0)), np.log1p(v.gross_tonnage.fillna(0)), (v.year_built.fillna(2000) - 2000) / 10,
             v.has_imo.fillna(0), chg.get('flag', pd.Series(0, index=ids)), chg.get('name', pd.Series(0, index=ids)),
             np.log1p(li), np.log1p(pc), np.log1p(v.owner_id.map(fleet).fillna(1))]
    return np.column_stack([np.asarray(c, dtype=np.float32) for c in cols])


def derive(s):
    """Raw ping array (n x len(RAW)) -> location-invariant channels (n x C)."""
    ts = s[:, R['ts']]
    dt = np.diff(ts, prepend=ts[0]) / 3600.0
    sog = s[:, R['sog']]
    dsog = np.diff(sog, prepend=sog[0])
    cog = s[:, R['cog']]
    dcog = (np.diff(cog, prepend=cog[0]) + 180) % 360 - 180
    hdg = s[:, R['heading']]
    hdg_cog = np.abs((hdg - cog + 180) % 360 - 180)
    rot = s[:, R['rot']]
    nav = s[:, R['nav_status']]
    lat, lon = s[:, R['lat']], s[:, R['lon']]
    step = np.hypot(np.diff(lat, prepend=lat[0]), np.diff(lon, prepend=lon[0]) * np.cos(np.deg2rad(lat))) * KM
    implied = step / np.maximum(dt, 1 / 60) / 1.852
    dra = s[:, R['draught']]
    L = s[:, R['L']]
    chans = [
        np.log1p(np.clip(dt, 0, 72)), sog / 10, np.clip(dsog, -10, 10) / 5, dcog / 180, np.abs(dcog) / 180,
        np.nan_to_num(hdg_cog / 180), np.isnan(hdg).astype(float),
        np.nan_to_num(np.clip(rot, -127, 127) / 127), np.isnan(rot).astype(float),
        *[(nav == k).astype(float) for k in NAV_CODES], (~np.isin(nav, NAV_CODES)).astype(float),
        np.nan_to_num(dra / 10), np.isnan(dra).astype(float),
        (np.abs(np.diff(np.nan_to_num(dra), prepend=np.nan_to_num(dra[0]))) > 1).astype(float),
        s[:, R['sat']], np.nan_to_num(s[:, R['rssi']]), s[:, R['classB']], s[:, R['is_night']],
        np.log1p(np.clip(np.nan_to_num(s[:, R['depth_m']]), 0, None)), np.log1p(np.clip(np.nan_to_num(s[:, R['dist_shore_km']]), 0, None)),
        np.log1p(s[:, R['port_km']]), np.log1p(s[:, R['zone_km']]), (s[:, R['zone_km']] == 0).astype(float),
        np.log1p(step), np.log1p(np.clip(implied, 0, 500)), (implied > 40).astype(float),
        (np.abs(np.diff(np.nan_to_num(L), prepend=np.nan_to_num(L[0]))) > 0).astype(float),
        np.log1p(s[:, R['nn_km']]), s[:, R['nn_sog']] / 10, np.log1p(s[:, R['nn_n2']]), (s[:, R['nn_km']] < 2).astype(float),
        # v2 channels: shore receiver hearing a ship that claims to be beyond its ~70 km range (spoofing sign),
        # and signed draught change (loading / unloading at sea)
        ((1 - s[:, R['sat']]) * (np.nan_to_num(s[:, R['dist_shore_km']]) > 70)).astype(float),
        np.clip(np.diff(np.nan_to_num(dra), prepend=np.nan_to_num(dra[0])), -3, 3) / 3,
    ]
    if CHANNELS_V1:
        chans = chans[:-2]
    return np.column_stack(chans).astype(np.float32)


def augment(s, rng):
    """Make a train track look like a sparser, gappier test-sea track."""
    n = len(s)
    if n < 8:
        return s
    keep = rng.random(n) < rng.uniform(0.55, 1.0)
    if rng.random() < 0.6:
        w = int(n * rng.uniform(0.05, 0.3))
        a = rng.integers(0, max(1, n - w))
        keep[a:a + w] = False
    keep[0] = keep[-1] = True
    return s[keep]


def cap_len(s, max_len, rng=None):
    if len(s) <= max_len:
        return s
    if rng is None:
        idx = np.linspace(0, len(s) - 1, max_len).round().astype(int)
    else:
        idx = np.sort(rng.choice(len(s), max_len, replace=False))
    return s[idx]


class Tracks(torch.utils.data.Dataset):
    def __init__(self, seqs, stat, y, mu, sd, train, max_len, seed=0):
        self.seqs, self.stat, self.y, self.mu, self.sd = seqs, stat, y, mu, sd
        self.train, self.max_len, self.seed = train, max_len, seed

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, np.random.randint(1 << 30))) if self.train else None
        s = self.seqs[i]
        if self.train:
            s = augment(s, rng)
        s = cap_len(s, self.max_len, rng)
        x = np.clip(np.nan_to_num((derive(s) - self.mu) / self.sd), -8, 8)
        return x.astype(np.float32), self.stat[i], (self.y[i] if self.y is not None else -1)


def collate(batch):
    L = max(len(b[0]) for b in batch)
    C = batch[0][0].shape[1]
    x = np.zeros((len(batch), L, C), np.float32)
    m = np.zeros((len(batch), L), np.float32)
    for k, (xi, _, _) in enumerate(batch):
        x[k, :len(xi)] = xi
        m[k, :len(xi)] = 1
    st = np.stack([b[1] for b in batch])
    y = np.array([b[2] for b in batch])
    return torch.from_numpy(x).transpose(1, 2), torch.from_numpy(m), torch.from_numpy(st), torch.from_numpy(y)


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, h, dil, drop):
        super().__init__()
        self.conv1 = nn.Conv1d(h, h, 5, padding=2 * dil, dilation=dil)
        self.conv2 = nn.Conv1d(h, h, 1)
        self.norm = nn.GroupNorm(8, h)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        y = self.conv2(self.drop(F.gelu(self.norm(self.conv1(x)))))
        return (x + y) * m


class Net(nn.Module):
    def __init__(self, cin, cstat, ncls, h=128, drop=0.15, arch='cnn'):
        super().__init__()
        self.arch = arch
        self.inp = nn.Conv1d(cin, h, 1)
        self.blocks = nn.ModuleList([Block(h, d, drop) for d in (1, 2, 4, 8, 1, 2, 4, 8)])
        if arch == 'gru':
            self.gru = nn.GRU(h, h // 2, num_layers=1, batch_first=True, bidirectional=True)
        elif arch != 'cnn':
            raise ValueError(f'unknown arch {arch}')
        self.att = nn.Conv1d(h, 1, 1)
        self.stat = nn.Sequential(nn.Linear(cstat, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * h + 64, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, ncls))

    def forward(self, x, m, st):
        mm = m.unsqueeze(1)
        x = self.inp(x) * mm
        for b in self.blocks:
            x = b(x, mm)
        if self.arch == 'gru':
            L = x.shape[2]
            lengths = m.sum(1).long().clamp(min=1).cpu()
            seq = nn.utils.rnn.pack_padded_sequence(x.transpose(1, 2).float(), lengths, batch_first=True, enforce_sorted=False)
            with torch.autocast(x.device.type, enabled=False):
                out, _ = self.gru(seq)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
            x = (x + out.transpose(1, 2).to(x.dtype)) * mm
        mean = x.sum(2) / mm.sum(2).clamp(min=1)
        mx = x.masked_fill(mm == 0, -1e4).max(2).values
        a = self.att(x).masked_fill(mm == 0, -1e4).softmax(2)
        att = (x * a).sum(2)
        return self.head(torch.cat([mean, mx, att, self.stat(st)], 1))


def _obj(seqs):
    out = np.empty(len(seqs), dtype=object)
    for i, s in enumerate(seqs):
        out[i] = s
    return out


def predict(model, loader, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for x, m, st, _ in loader:
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                out.append(model(x.to(dev), m.to(dev), st.to(dev)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None, help='only the first N ships per split (smoke test)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arch', default='cnn', choices=['cnn', 'gru'], help='gru = CNN stem + BiGRU')
    ap.add_argument('--channels', default='v2', choices=['v1', 'v2'], help='v1 = original 36 inputs (run 1); v2 = 38 inputs')
    ap.add_argument('--loss', default='ce', choices=['ce', 'bsm'], help='bsm = balanced softmax (logit-adjusted)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global CHANNELS_V1
    CHANNELS_V1 = a.channels == 'v1'
    lp = f'{a.out}/log.txt'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f'device {dev}; args {vars(a)}', lp)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    cache = f'{a.out}/cache_{a.limit}.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        tr_ids, tr_seqs, te_ids, te_seqs = z['tr_ids'], list(z['tr_seqs']), z['te_ids'], list(z['te_seqs'])
        log('loaded cached ping arrays', lp)
    else:
        tr_ids, tr_seqs = load_split(a.data, 'train', a.limit)
        log(f'train pings ready: {len(tr_ids)} ships', lp)
        te_ids, te_seqs = load_split(a.data, 'test', a.limit)
        log(f'test pings ready: {len(te_ids)} ships', lp)
        np.savez(cache, tr_ids=tr_ids, tr_seqs=_obj(tr_seqs), te_ids=te_ids, te_seqs=_obj(te_seqs))

    lab = pd.read_csv(f'{a.data}/train_labels.csv').set_index('ship_id').label.reindex(tr_ids)
    if lab.isna().any():
        raise ValueError('train ships without labels')
    classes = sorted(pd.read_csv(f'{a.data}/train_labels.csv').label.unique())
    y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy()
    fo = pd.read_csv(a.folds).set_index('ship_id').fold.reindex(tr_ids)
    if fo.isna().any():
        raise ValueError('ships missing from folds file')
    fo = fo.to_numpy().astype(int)

    st_tr, st_te = static_table(a.data, tr_ids), static_table(a.data, te_ids)
    smu, ssd = st_tr.mean(0), np.maximum(st_tr.std(0), 0.05)
    st_tr, st_te = (st_tr - smu) / ssd, (st_te - smu) / ssd
    sample = np.concatenate([derive(s) for s in tr_seqs[:: max(1, len(tr_seqs) // 3000)]])
    mu, sd = np.nanmean(sample, 0), np.maximum(np.nanstd(sample, 0), 0.05)  # floor: rare flags must not blow up in fp16
    C = sample.shape[1]
    log(f'{C} per-ping channels, {st_tr.shape[1]} static features', lp)

    cnt = np.bincount(y, minlength=len(classes)).astype(float)
    cw = torch.tensor((cnt.sum() / (len(classes) * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32, device=dev)
    log_prior = torch.tensor(np.log(np.maximum(cnt, 1) / cnt.sum()), dtype=torch.float32, device=dev)

    mk = lambda idx, train, seed=0: torch.utils.data.DataLoader(
        Tracks([tr_seqs[i] for i in idx], st_tr[idx], y[idx], mu, sd, train, a.max_len, seed),
        batch_size=a.bs, shuffle=train, num_workers=a.workers, collate_fn=collate, drop_last=train,
        persistent_workers=a.workers > 0)
    te_loader = torch.utils.data.DataLoader(Tracks(te_seqs, st_te, None, mu, sd, False, a.max_len),
                                            batch_size=a.bs, num_workers=a.workers, collate_fn=collate)

    train_pred = np.zeros((len(tr_ids), len(classes)), np.float32)
    test_pred = np.zeros((len(te_ids), len(classes)), np.float32)
    ho = np.flatnonzero(fo == -1)
    ho_loader = mk(ho, False)
    for k in range(5):
        tri, vai = np.flatnonzero((fo >= 0) & (fo != k)), np.flatnonzero(fo == k)
        model = Net(C, st_tr.shape[1], len(classes), arch=a.arch).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
        tl, vl = mk(tri, True, seed=a.seed * 100 + k), mk(vai, False)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.15)
        scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
        for ep in range(a.epochs):
            model.train()
            tot = 0.0
            for x, m, st, yy in tl:
                x, m, st, yy = x.to(dev), m.to(dev), st.to(dev), yy.to(dev)
                with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                    out = model(x, m, st).float()
                    if a.loss == 'bsm':
                        loss = F.cross_entropy(out + log_prior, yy, label_smoothing=0.1)
                    else:
                        loss = F.cross_entropy(out, yy, weight=cw, label_smoothing=0.1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite loss in fold {k} epoch {ep + 1}')
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
            if ep % 5 == 4 or ep == a.epochs - 1:
                pv = predict(model, vl, dev)
                log(f'fold {k} epoch {ep + 1}: train loss {tot / len(tl):.4f}  val macro-F1 {f1_score(y[vai], pv.argmax(1), average="macro"):.4f}', lp)
        train_pred[vai] = predict(model, vl, dev)
        if len(ho):
            train_pred[ho] += predict(model, ho_loader, dev) / 5
        test_pred += predict(model, te_loader, dev) / 5
        torch.save(model.state_dict(), f'{a.out}/model_fold{k}.pt')

    cv = fo >= 0
    log(f'CV macro-F1 {f1_score(y[cv], train_pred[cv].argmax(1), average="macro"):.4f}', lp)
    if len(ho):
        log(f'holdout macro-F1 {f1_score(y[ho], train_pred[ho].argmax(1), average="macro"):.4f}', lp)
    np.save(f'{a.out}/train_pred_seq.npy', train_pred)
    np.save(f'{a.out}/test_pred_seq.npy', test_pred)
    np.savetxt(f'{a.out}/train_ids.txt', tr_ids, fmt='%s')
    np.savetxt(f'{a.out}/test_ids.txt', te_ids, fmt='%s')
    json.dump(classes, open(f'{a.out}/classes.json', 'w'))
    log('done', lp)


if __name__ == '__main__':
    main()
