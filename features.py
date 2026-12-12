"""Per-ship features for Dark Fleet (Hack4Hack Round 2).

build_split(split) -> DataFrame indexed by ship_id, same columns for train / unlabelled / test.
No absolute lat/lon features: train (Arabian Sea) and test (Bay of Bengal) are different seas.
"""
import numpy as np
import pandas as pd
from matplotlib.path import Path
from scipy.spatial import cKDTree

import os
D = os.environ.get('DF_DATA', 'data')
COLS = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'heading', 'rot', 'nav_status', 'draught',
        'msg_type', 'receiver', 'rssi', 'ais_class', 'dim_bow', 'dim_stern', 'destination',
        'wind_speed', 'wave_height', 'current_speed', 'depth_m', 'dist_shore_km', 'is_night']
KM = 111.0


def _region_of(split):
    return 'AS' if split == 'train' else 'BB'


def _zone_geometry(region):
    z = pd.read_csv(f'{D}/protected_zones.csv')
    z = z[z.region == region].sort_values(['zone_id', 'vertex'])
    paths, edge_pts = [], []
    for _, g in z.groupby('zone_id'):
        v = g[['lon', 'lat']].to_numpy()
        paths.append(Path(v))
        closed = np.vstack([v, v[:1]])
        for a, b in zip(closed[:-1], closed[1:]):
            t = np.linspace(0, 1, 20)[:, None]
            edge_pts.append(a + t * (b - a))
    if not paths:
        raise ValueError(f'no protected zones for region {region}')
    return paths, np.vstack(edge_pts)


def zone_distance_km(lon, lat, region):
    paths, edges = _zone_geometry(region)
    c = np.cos(np.deg2rad(np.nanmedian(lat)))
    tree = cKDTree(np.c_[edges[:, 0] * c, edges[:, 1]])
    d, _ = tree.query(np.c_[lon * c, lat])
    d = d * KM
    inside = np.zeros(len(lon), bool)
    for pth in paths:
        inside |= pth.contains_points(np.c_[lon, lat])
    d[inside] = 0.0
    return d


def port_distance_km(lon, lat, region):
    ports = pd.read_csv(f'{D}/ports.csv')
    pid = ports.columns[0]
    reg_ports = ports[ports[pid].str.startswith(('P0', 'R01') if region == 'AS' else ('P1', 'R02'))]
    if reg_ports.empty:
        raise ValueError(f'no ports for region {region}')
    c = np.cos(np.deg2rad(np.nanmedian(lat)))
    tree = cKDTree(np.c_[reg_ports.lon.to_numpy() * c, reg_ports.lat.to_numpy()])
    d, _ = tree.query(np.c_[lon * c, lat])
    return d * KM


def ping_frame(split):
    p = pd.read_parquet(f'{D}/{split}_pings.parquet', columns=COLS)
    p = p.drop_duplicates().sort_values(['ship_id', 'ts'], kind='mergesort').reset_index(drop=True)
    region = _region_of(split)
    new = p.ship_id.ne(p.ship_id.shift())
    dt = p.ts.diff().where(~new) / 3600.0
    dcog = ((p.cog.diff() + 180) % 360 - 180).abs().where(~new)
    dsog = p.sog.diff().abs().where(~new)
    c = np.cos(np.deg2rad(p.lat))
    step = np.hypot(p.lat.diff(), p.lon.diff() * c) * KM
    step = step.where(~new)
    implied = step / dt.where(dt > 0)
    hdg = p.heading.where(p.heading != 511)
    hdg_cog = ((hdg - p.cog + 180) % 360 - 180).abs()
    rot = p.rot.where(p.rot != -128)
    zone_km = zone_distance_km(p.lon.to_numpy(), p.lat.to_numpy(), region)
    port_km = port_distance_km(p.lon.to_numpy(), p.lat.to_numpy(), region)
    return p.assign(dt=dt, dcog=dcog, dsog=dsog, step=step, implied_kn=implied / 1.852, hdg_cog=hdg_cog,
                    rot_ok=rot, zone_km=zone_km, port_km=port_km,
                    slow=p.sog < 1, fishspd=p.sog.between(2, 5), fast=p.sog > 8,
                    sat=p.receiver.eq('S'), classB=p.ais_class.eq('B'),
                    in_zone=zone_km == 0, near_zone=zone_km < 10,
                    big_turn=dcog > 45, gap2=dt > 2, jump=(implied / 1.852) > 40)


def ping_features(p):
    g = p.groupby('ship_id', sort=True)
    f = pd.DataFrame({
        'n_pings': g.size(),
        'dur_h': (g.ts.max() - g.ts.min()) / 3600.0,
        'dt_med': g.dt.median(), 'gap_max': g.dt.max(), 'gaps2': g.gap2.sum(),
        'sog_mean': g.sog.mean(), 'sog_std': g.sog.std(),
        'sog_q10': g.sog.quantile(0.1), 'sog_q50': g.sog.median(), 'sog_q90': g.sog.quantile(0.9),
        'slow_share': g.slow.mean(), 'fishspd_share': g.fishspd.mean(), 'fast_share': g.fast.mean(),
        'dsog_mean': g.dsog.mean(), 'dcog_mean': g.dcog.mean(), 'dcog_med': g.dcog.median(),
        'big_turn_share': g.big_turn.mean(), 'hdg_cog_med': g.hdg_cog.median(),
        'hdg_missing': g.heading.apply(lambda s: (s == 511).mean()),
        'rot_missing': g.rot_ok.apply(lambda s: s.isna().mean()), 'rot_abs': g.rot_ok.apply(lambda s: s.abs().mean()),
        'draught_med': g.draught.median(), 'draught_std': g.draught.std(),
        'sat_share': g.sat.mean(), 'rssi_mean': g.rssi.mean(), 'classB': g.classB.mean(),
        'ais_len': (g.dim_bow.median() + g.dim_stern.median()),
        'dest_nuniq': g.destination.nunique(),
        'wind': g.wind_speed.mean(), 'wave': g.wave_height.mean(), 'current': g.current_speed.mean(),
        'depth_med': g.depth_m.median(), 'shore_med': g.dist_shore_km.median(), 'shore_min': g.dist_shore_km.min(),
        'night': g.is_night.mean(),
        'path_km': g.step.sum(), 'step_max': g.step.max(),
        'implied_max_kn': g.implied_kn.max(), 'jump_n': g.jump.sum(),
        'zone_min_km': g.zone_km.min(), 'zone_med_km': g.zone_km.median(),
        'in_zone_share': g.in_zone.mean(), 'near_zone_share': g.near_zone.mean(),
        'port_min_km': g.port_km.min(), 'port_med_km': g.port_km.median(),
    })
    for k in (0, 1, 5, 7):
        f[f'nav{k}'] = g.nav_status.apply(lambda s, k=k: (s == k).mean())
    for k in sorted(p.msg_type.dropna().unique()):
        f[f'msg{int(k)}'] = g.msg_type.apply(lambda s, k=k: (s == k).mean())
    first, last = g.first(), g.last()
    disp = np.hypot(last.lat - first.lat, (last.lon - first.lon) * np.cos(np.deg2rad(first.lat))) * KM
    f['straightness'] = disp / f.path_km.replace(0, np.nan)
    f['lat_range_km'] = (g.lat.max() - g.lat.min()) * KM
    f['lon_range_km'] = (g.lon.max() - g.lon.min()) * KM * np.cos(np.deg2rad(g.lat.mean()))
    f['gaps2_per_day'] = f.gaps2 / (f.dur_h / 24).clip(lower=0.25)
    f['slow_fishspd_shoreish'] = f.fishspd_share * (f.shore_med < 50)
    return f


def side_features(ids):
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    v['owner_fleet'] = v.owner_id.map(v.owner_id.value_counts())
    rh = pd.read_csv(f'{D}/registry_history.csv')
    chg = pd.crosstab(rh.ship_id, rh.field).add_prefix('chg_')
    pc = pd.read_csv(f'{D}/port_calls.csv', parse_dates=['arrival', 'departure'])
    pc['dwell_h'] = (pc.departure - pc.arrival).dt.total_seconds() / 3600
    pcf = pc.groupby('ship_id').agg(pc_n=('port_id', 'size'), pc_dwell=('dwell_h', 'mean'),
                                    pc_R=('port_id', lambda s: s.str.startswith('R').mean()))
    li = pd.read_csv(f'{D}/licences.csv')
    lif = li.groupby('ship_id').agg(lic_n=('sector_id', 'size'), lic_gears=('gear', 'nunique'))
    for gear in ('trawl', 'longline', 'purse_seine'):
        lif[f'lic_{gear}'] = li[li.gear == gear].groupby('ship_id').size()
    out = pd.DataFrame(index=pd.Index(ids, name='ship_id'))
    out = out.join(v[['vessel_type', 'length_m', 'gross_tonnage', 'year_built', 'has_imo', 'owner_fleet']])
    out = out.join(chg).join(pcf).join(lif)
    fill0 = [c for c in out.columns if c.startswith(('chg_', 'pc_n', 'lic_'))]
    out[fill0] = out[fill0].fillna(0)
    out['vessel_type'] = out.vessel_type.astype('category')
    return out


def close_pairs(split, tb=900, cell=0.1, maxg=60):
    """Ship pairs whose 15-min mean positions come within 2 km. n05 = slots within 0.5 km."""
    p = pd.read_parquet(f'{D}/{split}_pings.parquet', columns=['ship_id', 'ts', 'lat', 'lon', 'sog'])
    p['b'] = p.ts // tb
    bp = p.groupby(['ship_id', 'b'], sort=False).agg(lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean')).reset_index()
    fr = []
    for o, (a, c) in enumerate([(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]):
        fr.append(pd.DataFrame({'ship_id': bp.ship_id.values, 'b': bp.b.values, 'o': o,
                                'la': np.floor(bp.lat.values / cell + a).astype(np.int32),
                                'lo': np.floor(bp.lon.values / cell + c).astype(np.int32)}))
    k = pd.concat(fr)
    g = k.groupby(['o', 'b', 'la', 'lo']).ship_id.transform('size')
    k = k[(g >= 2) & (g <= maxg)]
    m = k.merge(k, on=['o', 'b', 'la', 'lo'])
    m = m[m.ship_id_x < m.ship_id_y][['ship_id_x', 'ship_id_y', 'b']].drop_duplicates()
    x = bp.set_index(['ship_id', 'b'])
    A = x.reindex(pd.MultiIndex.from_arrays([m.ship_id_x, m.b])).to_numpy()
    B = x.reindex(pd.MultiIndex.from_arrays([m.ship_id_y, m.b])).to_numpy()
    m['d'] = np.hypot(A[:, 0] - B[:, 0], (A[:, 1] - B[:, 1]) * np.cos(np.deg2rad(A[:, 0]))) * KM
    m['sa'], m['sb'] = A[:, 2], B[:, 2]
    m = m[m.d < 2]
    m['c05'] = m.d < 0.5
    pr = m.groupby(['ship_id_x', 'ship_id_y']).agg(n2=('b', 'nunique'), n05=('c05', 'sum'), dmin=('d', 'min'),
                                                   sa=('sa', 'median'), sb=('sb', 'median'),
                                                   b0=('b', 'min'), b1=('b', 'max')).reset_index()
    pr['span_h'] = (pr.b1 - pr.b0 + 1) * tb / 3600
    return pr


def pair_features(split, ids):
    pr = close_pairs(split)
    a = pd.concat([pr.rename(columns={'ship_id_x': 's', 'ship_id_y': 'o', 'sa': 'own_sog', 'sb': 'oth_sog'}),
                   pr.rename(columns={'ship_id_y': 's', 'ship_id_x': 'o', 'sb': 'own_sog', 'sa': 'oth_sog'})])
    vt = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id').vessel_type
    best = a.sort_values(['n05', 'n2'], ascending=False).drop_duplicates('s').set_index('s')
    g = a.groupby('s')
    f = pd.DataFrame({
        'pair_n05': best.n05, 'pair_n2': best.n2, 'pair_dmin': best.dmin, 'pair_span_h': best.span_h,
        'pair_own_sog': best.own_sog, 'pair_oth_sog': best.oth_sog,
        'pair_oth_type': best.o.map(vt),
        'pair_k2': g.n05.apply(lambda s: (s >= 2).sum()),
    }).reindex(ids)
    f[['pair_n05', 'pair_n2', 'pair_k2']] = f[['pair_n05', 'pair_n2', 'pair_k2']].fillna(0)
    f['pair_oth_type'] = f.pair_oth_type.fillna('none').astype('category')
    return f


def build_split(split):
    p = ping_frame(split)
    f = ping_features(p)
    f = f.join(side_features(f.index)).join(pair_features(split, f.index))
    f['len_ratio'] = f.ais_len / f.length_m
    if f.index.duplicated().any():
        raise ValueError('duplicate ship ids')
    return f
