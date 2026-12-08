import argparse, pathlib
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_ljungbox
from knee_oa_analysis import load, input_archive, MEAS, apc

def transform(y, X, rho):
    w = np.sqrt(1 - rho * rho)
    return (np.r_[w * y[0], y[1:] - rho * y[:-1]], np.vstack([w * X[0], X[1:] - rho * X[:-1]]))

def fit_model(y, X, fix=None):
    n = len(y)

    def calc(rho, ret=False):
        z, A = transform(y, X, rho)
        if fix is None:
            b = np.linalg.lstsq(A, z, rcond=None)[0]
        else:
            idx, value = fix
            mask = np.arange(A.shape[1]) != idx
            b = np.zeros(A.shape[1])
            b[idx] = value
            b[mask] = np.linalg.lstsq(A[:, mask], z - A[:, idx] * value, rcond=None)[0]
        e = z - A @ b
        sse = max(np.dot(e, e), np.finfo(float).tiny)
        ll = -0.5 * n * (np.log(2 * np.pi * sse / n) + 1) + 0.5 * np.log1p(-rho * rho)
        return (ll, b, e) if ret else -ll
    grid = np.linspace(-0.995, 0.9995, 41)
    j = int(np.argmin([calc(r) for r in grid]))
    lo = grid[max(0, j - 1)]
    hi = grid[min(len(grid) - 1, j + 1)]
    sol = minimize_scalar(calc, bounds=(lo, hi), method='bounded', options={'xatol': 1e-08})
    rho = float(sol.x)
    ll, b, e = calc(rho, True)
    return (rho, ll, b, e, bool(sol.success))

def fit_full(g):
    y = np.log(g.val.to_numpy())
    t = g.year.to_numpy() - 1990
    assert np.array_equal(t, np.arange(34)) and np.isfinite(y).all()
    X = np.column_stack([np.ones(len(t)), t])
    rho, ll, b, e, success = fit_model(y, X)
    cutoff = chi2.ppf(0.95, 1)
    center = b[1]

    def target(v):
        return 2 * (ll - fit_model(y, X, (1, v))[1]) - cutoff
    bounds = []
    for direction in [-1, 1]:
        step = 0.0005
        edge = center + direction * step
        while target(edge) < 0 and step < 1:
            step *= 2
            edge = center + direction * step
        try:
            bounds.append(brentq(target, min(center, edge), max(center, edge), xtol=1e-10))
        except ValueError:
            bounds.append(np.nan)
    return {'AR1_APC': float(apc(center)), 'AR1_profile_low': float(apc(bounds[0])), 'AR1_profile_high': float(apc(bounds[1])), 'AR1_rho': rho, 'AR1_loglik': ll, 'AR1_fit_success': success, 'AR1_near_unit_root': rho >= 0.98, 'AR1_whitened_DW': durbin_watson(e), 'AR1_whitened_LjungBox3_p': acorr_ljungbox(e, lags=[3], return_df=True).lb_pvalue.iloc[0]}

def run(inp, out):
    d = load(input_archive(inp, 'Rate'))
    d['measure'] = d.measure_id.map(MEAS)
    d = d[d.measure.notna() & (d.age_name == 'Age-standardized')]
    keys = ['location_id', 'location_name', 'measure', 'sex_name', 'age_name']
    rows = []
    for k, g in d.groupby(keys, sort=False):
        g = g.sort_values('year')
        r = fit_full(g)
        r.update(dict(zip(keys, k)))
        rows.append(r)
    a = pd.DataFrame(rows)
    assert len(a) == 432
    out.mkdir(parents=True, exist_ok=True)
    a.to_csv(out / 'AR1_likelihood_sensitivity.csv', index=False)
    print('Fits:', len(a), 'successful:', sum(a.AR1_fit_success), 'near unit:', sum(a.AR1_near_unit_root), 'remaining LjungBox p<.05:', sum(a.AR1_whitened_LjungBox3_p < 0.05))
    print(a[a.location_id.isin([1, 42, 56, 73]) & (a.sex_name == 'Both')][['location_name', 'measure', 'AR1_APC', 'AR1_profile_low', 'AR1_profile_high', 'AR1_rho', 'AR1_whitened_LjungBox3_p']].to_string(index=False))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    a = p.parse_args()
    run(a.input, a.out)
