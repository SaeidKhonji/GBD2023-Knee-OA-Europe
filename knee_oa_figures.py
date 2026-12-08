import argparse, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from knee_oa_analysis import load, input_archive, REGIONS, REGID, MEAS, SEX

def plot_sdi(out):
    q = pd.read_csv(out / 'SDI_matched_observations.csv')
    f = pd.read_csv(out / 'SDI_LOWESS_recalculated.csv')
    figdir = out / 'other_figures'
    figdir.mkdir(exist_ok=True, parents=True)
    palette = list(plt.get_cmap('tab20').colors) + [plt.get_cmap('tab20b').colors[i] for i in (0, 4, 8, 12)]
    markers = ('o', 's', 'v', 'P', 'h', 'p')
    for m in MEAS.values():
        fig, axs = plt.subplots(3, 1, figsize=(14, 12), layout='constrained')
        for ax, (region, ids), panel in zip(axs, REGIONS.items(), 'ABC'):
            g = q[(q.measure == m) & q.location_id.isin(ids + [1, REGID[region]])]
            assert set(g.location_id) == set(ids + [1, REGID[region]])
            assert not g.duplicated(['location_id', 'year']).any()
            assert g.groupby('location_id').year.apply(lambda y: set(y) == set(range(1990, 2024))).all()
            country = g[g.location_id.isin(ids)]
            groups = sorted(country.groupby('location_id'), key=lambda item: item[1].location_name.iloc[0])
            for i, (_, x) in enumerate(groups):
                ax.scatter(x.sdi, x.val, s=22, color=palette[i], marker=markers[i % len(markers)], alpha=0.85, linewidths=0.4, label=x.location_name.iloc[0], zorder=2)
            x = g[g.location_id == 1]
            ax.scatter(x.sdi, x.val, s=25, color='black', marker='x', linewidths=1, label='Global (reference)', zorder=3)
            x = g[g.location_id == REGID[region]]
            ax.scatter(x.sdi, x.val, s=30, facecolors='none', edgecolors='#555555', marker='D', linewidths=1, label=f'{region} (reference)', zorder=3)
            x = f[(f.region == region) & (f.measure == m)].sort_values('sdi', kind='mergesort')
            assert len(x) == len(country)
            ax.plot(x.sdi, x.fitted_rate, color='black', lw=2, label='Country-only LOWESS', zorder=4)
            ax.set_title(f'{panel}. {region}', loc='left')
            ax.set_ylabel('Rate per 100,000')
            ax.set_xlabel('SDI')
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.grid(alpha=0.2)
            ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=False, ncol=2, columnspacing=0.9, handletextpad=0.4)
        fig.suptitle(f'Knee osteoarthritis: {m.lower()} and SDI, 1990–2023')
        fig.savefig(figdir / f'SDI_{m}.pdf', bbox_inches='tight')
        plt.close(fig)
    print('Created three SDI figures with country-specific legends.')

def main(inp, out):
    d = load(input_archive(inp, 'Number'))
    d['measure'] = d.measure_id.map(MEAS)
    d = d[d.measure.notna() & (d.age_id == 22) & d.year.isin([1990, 2023])]
    assert len(d) == 864 and set(d.year) == {1990, 2023}
    asr = pd.read_csv(out / 'age_standardized_rates_APC_HAC.csv')
    k = ['location_id', 'measure', 'sex_name']
    a = asr.copy()
    for y in (1990, 2023):
        g = d[d.year == y][k + ['val', 'lower', 'upper']].rename(columns={'val': f'count_{y}', 'lower': f'count_UI_low_{y}', 'upper': f'count_UI_high_{y}'})
        a = a.merge(g, on=k, validate='one_to_one')
        assert len(a) == 432
    a['sex_order'] = a.sex_name.map({'Both': 0, 'Male': 1, 'Female': 2})
    order = [1, 42, 56, 73] + sorted([i for v in REGIONS.values() for i in v], key=lambda i: a[a.location_id == i].location_name.iloc[0])
    a['loc_order'] = a.location_id.map({v: i for i, v in enumerate(order)})
    tables = out / 'main_table_updates'
    tables.mkdir(exist_ok=True)
    for i, m in enumerate(['Prevalence', 'Incidence', 'YLDs'], 1):
        cols = ['location_name', 'sex_name', 'count_1990', 'count_UI_low_1990', 'count_UI_high_1990', 'count_2023', 'count_UI_low_2023', 'count_UI_high_2023', 'rate_1990', 'UI_low_1990', 'UI_high_1990', 'rate_2023', 'UI_low_2023', 'UI_high_2023', 'endpoint_change_pct', 'APC', 'HAC_CI_low', 'HAC_CI_high']
        a[a.measure == m].sort_values(['loc_order', 'sex_order'])[cols].to_csv(tables / f'Table_S{i}_working_HAC.csv', index=False)
    c = ['rate_2023', 'UI_low_2023', 'UI_high_2023', 'APC', 'HAC_CI_low', 'HAC_CI_high']
    b = a[a.sex_name == 'Both'].pivot(index=['location_id', 'location_name'], columns='measure', values=c)
    b.columns = [f'{m}_{v}' for v, m in b.columns]
    b.reset_index().set_index('location_id').loc[order].reset_index().to_csv(tables / 'Table_1_working_HAC.csv', index=False)
    rate = load(input_archive(inp, 'Rate'))
    rate['measure'] = rate.measure_id.map(MEAS)
    rate = rate[rate.measure.notna() & (rate.age_name == 'Age-standardized')]
    figdir = out / 'other_figures'
    figdir.mkdir(exist_ok=True)
    for m in MEAS.values():
        fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        for ax, (region, lid), panel in zip(axs, REGID.items(), 'ABC'):
            for sex, col in zip(SEX, ['#27864b', '#e18a28', '#2878b5']):
                g = rate[(rate.measure == m) & (rate.location_id == lid) & (rate.sex_name == sex)].sort_values('year')
                ax.plot(g.year, g.val, label=sex, c=col, lw=1.5, marker='o', ms=2.8)
            ax.set_title(f'{panel}. {region}', loc='left')
            ax.set_ylabel('Rate per 100,000')
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            ax.grid(alpha=0.22)
            ax.legend(loc='best', ncol=3, frameon=False)
        axs[-1].set_xlabel('Year')
        fig.suptitle(f'Knee osteoarthritis: age-standardized {m.lower()} rates')
        fig.tight_layout()
        fig.savefig(figdir / f'Trend_{m}.pdf', bbox_inches='tight')
        plt.close(fig)
    plot_sdi(out)
    import geopandas as gpd
    geo = gpd.read_file(inp / 'countries_with_ids.geojson')
    geo['location_id'] = pd.to_numeric(geo.location_id, errors='coerce')
    all_ids = [i for v in REGIONS.values() for i in v]
    sel = geo[geo.location_id.isin(all_ids)].copy()
    assert len(sel) == 44 and sel.location_id.is_unique
    geo.geometry = geo.geometry.simplify(0.035, preserve_topology=True)
    sel = geo[geo.location_id.isin(all_ids)].copy()
    for m in MEAS.values():
        vals = a[(a.sex_name == 'Both') & (a.measure == m) & a.location_id.isin(all_ids)]
        g = sel.merge(vals, on='location_id', validate='one_to_one')
        lo = min(g.rate_1990.min(), g.rate_2023.min())
        hi = max(g.rate_1990.max(), g.rate_2023.max())
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        for ax, y in zip(axs, [1990, 2023]):
            geo.plot(ax=ax, color='#e7e7e7', edgecolor='#a0a0a0', linewidth=0.25)
            g.plot(ax=ax, column=f'rate_{y}', cmap='YlOrRd', vmin=lo, vmax=hi, edgecolor='#666666', linewidth=0.3)
            ax.set_xlim(-26, 46)
            ax.set_ylim(29, 72)
            ax.set_axis_off()
            ax.set_title(str(y))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap='YlOrRd'), ax=list(axs), orientation='horizontal', fraction=0.05, pad=0.05)
        cb.set_label('Age-standardized rate per 100,000')
        cb.locator = MaxNLocator(5)
        cb.update_ticks()
        fig.suptitle(f'Knee osteoarthritis: {m.lower()}')
        fig.savefig(figdir / f'Map_{m}_1990_2023.pdf', bbox_inches='tight')
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 6))
        geo.plot(ax=ax, color='#e7e7e7', edgecolor='#a0a0a0', linewidth=0.25)
        g.plot(ax=ax, column='APC', cmap='Reds', edgecolor='#666666', linewidth=0.3, legend=True, legend_kwds={'label': 'Descriptive APC (%/year)', 'orientation': 'horizontal', 'shrink': 0.8})
        ax.set_xlim(-26, 46)
        ax.set_ylim(29, 72)
        ax.set_axis_off()
        ax.set_title(f'{m}: descriptive APC, 1990–2023')
        fig.savefig(figdir / f'Map_{m}_APC.pdf', bbox_inches='tight')
        plt.close(fig)
    print('Created main tables, trends, SDI and map figures. Map join: 44/44.')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=pathlib.Path)
    p.add_argument('--sdi-only', action='store_true')
    p.add_argument('--out', type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.sdi_only:
        plot_sdi(a.out)
    else:
        if a.input is None:
            p.error('--input is required unless --sdi-only is specified')
        main(a.input, a.out)
