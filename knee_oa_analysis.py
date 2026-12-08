import argparse, zipfile, pathlib
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox
from statsmodels.tsa.stattools import acf
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
REGIONS = {'Central Europe': list(range(43, 56)), 'Eastern Europe': list(range(57, 64)), 'Western Europe': list(range(74, 96)) + [367, 396]}
REGID = {'Central Europe': 42, 'Eastern Europe': 56, 'Western Europe': 73}
AGES = ['30-34 years', '35-39 years', '40-44 years', '45-49 years', '50-54 years', '55-59 years', '60-64 years', '65-69 years', '70-74 years', '75-79 years', '80-84 years', '85-89 years', '90-94 years', '95+ years']
MEAS = {5: 'Prevalence', 6: 'Incidence', 3: 'YLDs'}
SEX = ['Both', 'Female', 'Male']
LOCATION_IDS = {1, *REGID.values(), *(i for ids in REGIONS.values() for i in ids)}

def input_archive(inp, metric):
    paths = sorted(inp.glob(f'Knee OA_{metric}*.zip'))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one Knee OA_{metric}*.zip in {inp}')
    return paths[0]

def load(p):
    with zipfile.ZipFile(p) as z:
        d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist() if n.lower().endswith('.csv')], ignore_index=True)
    metric = 3 if p.name.startswith('Knee OA_Rate') else 1
    d = d[(d.cause_id == 1015) & (d.metric_id == metric) & d.location_id.isin(LOCATION_IDS) & d.sex_id.isin([1, 2, 3]) & d.measure_id.isin(MEAS) & d.year.between(1990, 2023)].copy()
    assert set(d.location_id) == LOCATION_IDS
    assert np.isfinite(d[['val', 'lower', 'upper']]).all().all()
    assert (d.lower <= d.val).all() and (d.val <= d.upper).all()
    names = d.dropna(subset=['location_name'])[['location_id', 'location_name']].drop_duplicates()
    assert names.location_id.is_unique
    d['location_name'] = d.location_id.map(names.set_index('location_id').location_name)
    assert d.location_name.notna().all()
    assert not d.duplicated(['location_id', 'measure_id', 'sex_id', 'age_id', 'year']).any()
    return d

def apc(b):
    return 100 * np.expm1(b)

def get_stats(g, segmented=False, detailed=True):
    g = g.sort_values('year')
    y = np.log(g.val.to_numpy())
    yr = g.year.to_numpy()
    assert np.array_equal(yr, np.arange(1990, 2024))
    assert np.isfinite(y).all()
    t = yr - 1990
    post = (yr >= 2020).astype(int)
    X = np.column_stack([np.ones(len(t)), t, post, post * (yr - 2020)]) if segmented else np.column_stack([np.ones(len(t)), t])
    m = sm.OLS(y, X).fit()
    r = m.resid
    h = m.get_robustcov_results(cov_type='HAC', maxlags=3, use_correction=True, use_t=True)

    def contrast(f, c):
        a = f.t_test(c)
        ci = a.conf_int()[0]
        return [float(apc(np.asarray(a.effect).item())), float(apc(ci[0])), float(apc(ci[1])), float(np.asarray(a.pvalue).item())]
    c = [0, 1, 0, 0] if segmented else [0, 1]
    o = contrast(m, c)
    v = contrast(h, c)
    out = dict(zip(['APC', 'OLS_CI_low', 'OLS_CI_high', 'OLS_p'], o))
    out.update(dict(zip(['HAC_APC', 'HAC_CI_low', 'HAC_CI_high', 'HAC_p'], v)))
    if not detailed:
        return (out, r)
    out.update(DW=float(durbin_watson(r)), resid_ACF1=float(acf(r, nlags=1, fft=False)[1]), BG_lag1_p=float(acorr_breusch_godfrey(m, nlags=1)[1]), BG_lag3_p=float(acorr_breusch_godfrey(m, nlags=3)[1]), LjungBox_lag3_p=float(acorr_ljungbox(r, lags=[3], return_df=True).lb_pvalue.iloc[0]), R2=m.rsquared, RMSE_log=float(np.sqrt(np.mean(r * r))))
    for lag in (1, 5):
        hh = m.get_robustcov_results(cov_type='HAC', maxlags=lag, use_correction=True, use_t=True)
        a = contrast(hh, c)
        out.update({f'HAC{lag}_CI_low': a[1], f'HAC{lag}_CI_high': a[2], f'HAC{lag}_p': a[3]})
    if not segmented:
        gl = sm.GLSAR(y, X, rho=1)
        fit = gl.iterative_fit(maxiter=30)
        a = contrast(fit, c)
        out.update(dict(zip(['GLSAR_APC', 'GLSAR_CI_low', 'GLSAR_CI_high', 'GLSAR_p'], a)))
        out['GLSAR_rho'] = float(gl.rho[0])
        out['GLSAR_converged'] = bool(fit.converged)
        out['GLSAR_whitened_DW'] = float(durbin_watson(fit.wresid))
    else:
        a = contrast(h, [0, 1, 0, 1])
        out.update(dict(zip(['post_APC', 'post_HAC_CI_low', 'post_HAC_CI_high', 'post_HAC_p'], a)))
        out['HAC_joint_Wald_F_p'] = float(h.f_test([[0, 0, 1, 0], [0, 0, 0, 1]]).pvalue)
        out['level_change_percent'] = float(apc(m.params[2]))
        out['post_slope_change_p'] = float(h.pvalues[3])
        out['pre_n'] = 30
        out['post_n'] = 4
    return (out, r)

def analyse(inp, out):
    out.mkdir(exist_ok=True, parents=True)
    d = load(input_archive(inp, 'Rate'))
    d['measure'] = d.measure_id.map(MEAS)
    under = d[~d.age_name.isin(AGES + ['Age-standardized'])]
    assert set(under.age_id) == {6, 7, 8, 9, 10, 28, 34, 238}
    assert len(under) == 48 * 3 * 3 * 34 * 8
    assert (under[['val', 'lower', 'upper']] == 0).all().all()
    d = d[d.measure.notna()].copy()
    keys = ['location_id', 'location_name', 'measure', 'sex_name', 'age_name']
    rows = []
    seg = []
    residual = []
    for k, g in d[d.age_name.isin(AGES + ['Age-standardized'])].groupby(keys, sort=False):
        g = g.sort_values('year')
        assert len(g) == 34 and (g.val > 0).all()
        a, r = get_stats(g, detailed=k[-1] == 'Age-standardized')
        rec = dict(zip(keys, k))
        a.update(rec)
        for year in (1990, 2023):
            v = g[g.year.eq(year)].iloc[0]
            a.update({f'rate_{year}': v.val, f'UI_low_{year}': v.lower, f'UI_high_{year}': v.upper})
        a['endpoint_change_pct'] = 100 * (a['rate_2023'] / a['rate_1990'] - 1)
        rows.append(a)
        if k[-1] == 'Age-standardized':
            b, rr = get_stats(g, True)
            b.update(rec)
            seg.append(b)
            if k[0] in (1, 42, 56, 73):
                for i, year in enumerate(g.year):
                    residual.append(dict(**rec, year=year, full_residual=r[i], break_residual=rr[i]))
    allr = pd.DataFrame(rows)
    cols = keys + ['rate_1990', 'UI_low_1990', 'UI_high_1990', 'rate_2023', 'UI_low_2023', 'UI_high_2023', 'endpoint_change_pct', 'APC', 'HAC_CI_low', 'HAC_CI_high', 'HAC_p']
    age = allr[allr.age_name != 'Age-standardized']
    asr = allr[allr.age_name == 'Age-standardized']
    assert len(age) == 6048 and len(asr) == 432
    age[cols].sort_values(['measure', 'location_id', 'sex_name', 'age_name']).to_csv(out / 'age_specific_rates_APC_all_locations.csv', index=False)
    age[age.location_id.isin(REGID.values())][cols].sort_values(['measure', 'location_id', 'sex_name', 'age_name']).to_csv(out / 'age_specific_rates_APC_subregions.csv', index=False)
    asr[cols].sort_values(['measure', 'location_id', 'sex_name']).to_csv(out / 'age_standardized_rates_APC_HAC.csv', index=False)
    asr.sort_values(['measure', 'location_id', 'sex_name']).to_csv(out / 'age_standardized_diagnostics.csv', index=False)
    age.to_csv(out / 'age_specific_diagnostics.csv', index=False)
    pd.DataFrame(seg).to_csv(out / 'segmented_2020_diagnostics.csv', index=False)
    pd.DataFrame(residual).to_csv(out / 'regional_residuals.csv', index=False)
    d[d.age_name.isin(AGES)][keys + ['year', 'val', 'lower', 'upper']].to_csv(out / 'annual_age_specific_rates.csv.gz', index=False, compression='gzip')
    s = pd.read_csv(inp / 'SDI_GBD2023.csv').rename(columns={'year_id': 'year', 'mean_value': 'sdi'})
    s = s[(s.model_version_id == 43351) & (s.covariate_id == 881) & (s.sex_id == 3) & (s.age_group_id == 22) & s.year.between(1990, 2023)].copy()
    assert not s.duplicated(['location_id', 'year']).any()
    q = d[(d.age_name == 'Age-standardized') & (d.sex_name == 'Both')].merge(s[['location_id', 'year', 'sdi']], on=['location_id', 'year'], how='left', validate='many_to_one')
    assert q.sdi.notna().all() and q.sdi.between(0, 1).all()
    matches = []
    sc = []
    for region, ids in REGIONS.items():
        for measure, g in q[q.location_id.isin(ids + [REGID[region], 1])].groupby('measure'):
            country = g[g.location_id.isin(ids)].sort_values('sdi', kind='mergesort')
            assert len(country) == len(ids) * 34
            fit = lowess(country.val, country.sdi, frac=0.3, it=0, delta=0, is_sorted=True, return_sorted=True, missing='drop')
            sc.append(pd.DataFrame({'region': region, 'measure': measure, 'sdi': fit[:, 0], 'fitted_rate': fit[:, 1]}))
            matches.append(dict(region=region, measure=measure, countries=len(ids), plotted=len(g), fit_n=len(country), missing=0, excluded='Global; ' + region, distinct_SDI=country.sdi.nunique()))
    pd.DataFrame(matches).to_csv(out / 'SDI_matching_audit.csv', index=False)
    pd.concat(sc).to_csv(out / 'SDI_LOWESS_recalculated.csv', index=False)
    q[keys + ['year', 'val', 'lower', 'upper', 'sdi']].to_csv(out / 'SDI_matched_observations.csv', index=False)
    figdir = out / 'age_figures'
    figdir.mkdir(exist_ok=True)
    for measure in MEAS.values():
        for year in (1990, 2023):
            fig, axs = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
            for ax, (region, lid), panel in zip(axs, REGID.items(), 'ABC'):
                g = d[(d.location_id == lid) & (d.measure == measure) & (d.year == year) & d.age_name.isin(AGES)]
                for sex, color in zip(SEX, ['#27864b', '#e18a28', '#2878b5']):
                    h = g[g.sex_name == sex].set_index('age_name').loc[AGES]
                    ax.plot(range(len(AGES)), h.val, marker='o', ms=4, label=sex, color=color, lw=1.6)
                ax.set_title(f'{panel}. {region}', loc='left', fontsize=12)
                ax.set_ylabel('Rate per 100,000')
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
                ax.grid(alpha=0.22)
                ax.legend(loc='upper left', ncol=3, frameon=False)
            axs[-1].set_xticks(range(len(AGES)), [a.replace(' years', '') for a in AGES], rotation=45, ha='right')
            axs[-1].set_xlabel('Age group (years)')
            fig.suptitle(f'Knee osteoarthritis: age-specific {measure.lower()} rates, {year}', fontsize=14)
            fig.tight_layout()
            fig.savefig(figdir / f'{measure}_{year}.pdf', bbox_inches='tight')
            plt.close(fig)
    fig, axs = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
    rr = pd.DataFrame(residual)
    for i, measure in enumerate(MEAS.values()):
        for j, lid in enumerate([1, 42, 56, 73]):
            ax = axs[i, j]
            g = rr[(rr.measure == measure) & (rr.location_id == lid) & (rr.sex_name == 'Both')]
            ax.plot(g.year, g.full_residual, label='Full period')
            ax.plot(g.year, g.break_residual, label='2020 break')
            ax.axhline(0, color='black', lw=0.6)
            ax.set_title(g.location_name.iloc[0] + ' | ' + measure, fontsize=9)
            ax.grid(alpha=0.2)
    axs[0, 0].legend(fontsize=8)
    fig.supxlabel('Year')
    fig.supylabel('Log-rate residual')
    fig.tight_layout()
    fig.savefig(out / 'regional_residual_diagnostics.pdf')
    plt.close(fig)
    fig, axs = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
    for i, measure in enumerate(MEAS.values()):
        for j, lid in enumerate([1, 42, 56, 73]):
            ax = axs[i, j]
            g = rr[(rr.measure == measure) & (rr.location_id == lid) & (rr.sex_name == 'Both')].sort_values('year')
            for col, label in [('full_residual', 'Full period'), ('break_residual', '2020 break')]:
                ax.plot(range(11), acf(g[col], nlags=10, fft=False), marker='o', ms=3, label=label)
            ax.axhline(0, color='black', lw=0.6)
            ax.set_title(g.location_name.iloc[0] + ' | ' + measure, fontsize=9)
            ax.grid(alpha=0.2)
    axs[0, 0].legend(fontsize=8)
    fig.supxlabel('Lag (years)')
    fig.supylabel('Residual autocorrelation')
    fig.tight_layout()
    fig.savefig(out / 'regional_residual_acf.pdf')
    plt.close(fig)
    print('rows', len(age), len(asr), 'BG1', int((asr.BG_lag1_p < 0.05).sum()), 'DW range', asr.DW.min(), asr.DW.median(), asr.DW.max())
    print(asr[asr.location_id.isin([1, 42, 56, 73]) & (asr.sex_name == 'Both')][['location_name', 'measure', 'APC', 'HAC_CI_low', 'HAC_CI_high', 'DW', 'resid_ACF1', 'BG_lag1_p', 'GLSAR_APC', 'GLSAR_rho']].to_string(index=False))
    print(pd.DataFrame(matches).to_string(index=False))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    a = p.parse_args()
    analyse(a.input, a.out)
