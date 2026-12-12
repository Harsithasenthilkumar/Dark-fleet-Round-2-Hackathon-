"""Rule-inspired per-ship features (v3 additions) for Dark Fleet."""
import numpy as np
import pandas as pd

import os
D = os.environ.get('DF_DATA', 'data')


def _sector_ids(lat, lon, region):
    s = pd.read_csv(f'{D}/sectors.csv')
    s = s[s.region == region]
    if s.empty:
        raise ValueError(f'no sectors for {region}')
    out = np.full(len(lat), None, dtype=object)
    for r in s.itertuples():
        m = (lat >= r.lat_min) & (lat < r.lat_max) & (lon >= r.lon_min) & (lon < r.lon_max)
        out[m] = r.sector_id
    return out


def extra_features(split):
    region = 'AS' if split == 'train' else 'BB'
    cols = ['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status', 'depth_m', 'current_speed', 'current_dir',
            'dim_bow', 'dim_stern', 'draught']
    p = pd.read_parquet(f'{D}/{split}_pings.parquet', columns=cols).drop_duplicates()
    p = p.sort_values(['ship_id', 'ts'], kind='mergesort').reset_index(drop=True)
    new = p.ship_id.ne(p.ship_id.shift())
    slow = p.sog < 3
    still = p.sog < 0.5
    fish = p.sog.between(2, 5)
    drift_diff = ((p.cog - p.current_dir + 180) % 360 - 180).abs()
    L = p.dim_bow + p.dim_stern
    # licence validity per fishing-speed ping
    sec = _sector_ids(p.lat.to_numpy(), p.lon.to_numpy(), region)
    li = pd.read_csv(f'{D}/licences.csv', parse_dates=['valid_from', 'valid_to'])
    day = pd.to_datetime(p.ts, unit='s')
    q = pd.DataFrame({'i': np.where(fish)[0], 'ship_id': p.ship_id[fish].values, 'sector_id': sec[fish.values],
                      'day': day[fish].values})
    j = q.merge(li, on=['ship_id', 'sector_id'], how='left')
    j['ok'] = (j.day >= j.valid_from) & (j.day <= j.valid_to)
    ok = j.groupby('i').ok.any()
    lic_ok = pd.Series(np.nan, index=p.index)
    lic_ok.loc[ok.index] = ok.astype(float)
    p = p.assign(
        still=still, shallow_still=still & (p.depth_m < 60), deep_still=still & (p.depth_m > 200),
        drift_al=slow & (p.sog > 0.2) & (drift_diff < 30),
        slow_moving=slow & (p.sog > 0.2),
        sog_cur=(p.sog / p.current_speed.replace(0, np.nan)).where(slow & (p.sog > 0.2)),
        nav1_moving=(p.nav_status == 1) & (p.sog > 2), nav2=(p.nav_status == 2), nav3=(p.nav_status == 3),
        nav7_fast=(p.nav_status == 7) & (p.sog > 8),
        lic_ok=lic_ok, fish=fish, no_sector=fish & pd.isna(sec),
        L_chg=(L.ne(L.shift()) & ~new & L.notna() & L.shift().notna()),
        dr_chg=((p.draught.diff().abs() > 1) & ~new),
    )
    g = p.groupby('ship_id', sort=True)
    f = pd.DataFrame({
        'x_still_share': g.still.mean(),
        'x_shallow_still': g.shallow_still.sum() / g.still.sum().clip(lower=1),
        'x_deep_still': g.deep_still.sum() / g.still.sum().clip(lower=1),
        'x_drift_align': g.drift_al.sum() / g.slow_moving.sum().clip(lower=1),
        'x_sog_over_current': g.sog_cur.median(),
        'x_nav1_moving': g.nav1_moving.mean(), 'x_nav2': g.nav2.mean(), 'x_nav3': g.nav3.mean(),
        'x_nav7_fast': g.nav7_fast.mean(),
        'x_lic_ok': g.lic_ok.mean(), 'x_lic_bad_n': g.lic_ok.apply(lambda s: (s == 0).sum()),
        'x_no_sector': g.no_sector.sum() / g.fish.sum().clip(lower=1),
        'x_len_chg': g.L_chg.sum(), 'x_draught_chg': g.dr_chg.sum(),
    })
    return f
