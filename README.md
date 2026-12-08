# GBD 2023 — Knee osteoarthritis in Europe

Study-specific Python scripts for the epidemiological analysis of knee osteoarthritis burden in Europe, 1990–2023. No IHME source data, geographic inputs or generated results are redistributed.

## Data acquisition

Use the [IHME GBD Results Tool](https://vizhub.healthdata.org/gbd-results/) and [GBD 2023 release](https://ghdx.healthdata.org/gbd-2023). Select Osteoarthritis knee (cause ID 1015), prevalence (5), incidence (6), and YLDs (3); both, female and male; the 48 locations listed in `locations.csv` (Global, three European GBD regions and 44 constituent locations). Use the GBD geographic hierarchy, not EU membership.

- Rate (metric 3): all annual years 1990–2023; age-standardized (27), individual age groups 30–34 through 95+ years and the eight younger groups in the study extraction: <1 year (28), 12–23 months (238), 2–4 (34), 5–9 (6), 10–14 (7), 15–19 (8), 20–24 (9), 25–29 (10). Save the original CSV exports together in one archive named `Knee OA_Rate.zip`.
- Number (metric 1): all ages (age ID 22), years 1990 and 2023, same cause, measures, locations and sexes. Save the original CSV exports together in one archive named `Knee OA_Number.zip`.
- Keep the original export columns: location_id, location_name, measure_id, sex_id, sex_name, age_id, age_name, cause_id, metric_id, year, val, lower, upper. Other causes, measures and locations are excluded by the scripts.
- SDI: obtain the GBD 2023 SDI covariate export from IHME (covariate ID 881, model version ID 43351, both sexes, all ages, 1990–2023). Save as `SDI_GBD2023.csv`, preserving location_id, year_id, mean_value, model_version_id, covariate_id, age_group_id and sex_id. The exact original download location and access date should be confirmed against the study's data acquisition record.
- Maps: obtain a licensed geographic boundary file, in geographic longitude/latitude coordinates, with a unique location_id for each of the 44 study countries/locations. Save as `countries_with_ids.geojson`. Exact map appearance depends on the boundary dataset; the original boundary provider and licence must be confirmed by the authors. Numerical estimates do not depend on map geometry.

Obtain the inputs independently under IHME's applicable data-use terms. Place all four files in the supplied `rawdata/` directory, alongside `run_all.py`. This directory contains only an empty `.gitkeep` placeholder in the repository. Its contents are excluded from Git. The Rate and Number archive names may include a suffix; the code requires exactly one matching archive per metric. Do not extract the two ZIP archives.

```text
GBD2023-Knee-OA-Europe/
├── run_all.py
├── knee_oa_analysis.py
├── knee_oa_ar1_sensitivity.py
├── knee_oa_figures.py
├── knee_oa_tables.py
├── requirements.txt
├── locations.csv
└── rawdata/
    ├── .gitkeep
    ├── Knee OA_Rate.zip
    ├── Knee OA_Number.zip
    ├── SDI_GBD2023.csv
    └── countries_with_ids.geojson
```

The four input files shown above must be obtained and added locally by each researcher; they are not included in this repository. Outputs are written to `results/`, which is also excluded from Git.

## Local execution

Reference environment: Python 3.13.5. Clone or download this repository and open a terminal in its root directory. Create an isolated virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then run:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

For inputs outside the repository:

```bash
python run_all.py --input "/path/to/inputs" --out "/path/to/results"
```

All inputs must be available locally before the complete run. The scripts can also be run individually in the order specified by `run_all.py`, using `--input` and `--out` (the workbook script only requires `--out`).

To regenerate only the three SDI figures from an existing successful analysis (without refitting models or reloading raw data):

```bash
python knee_oa_figures.py --sdi-only --out results
```

This command reads the existing SDI matching and LOWESS CSV files and replaces only the three SDI PDFs in `results/other_figures/`.

## Analysis

- Endpoint change: 100 × (rate in 2023 / rate in 1990 − 1). Descriptive full-period APC: 100 × (exp(slope) − 1), from OLS regression of log annual rates on year (34 observations). Original GBD 95% uncertainty intervals are retained for estimates but not propagated into the regression.
- Conventional OLS confidence intervals and p-values are diagnostic comparisons only. Exploratory conditional Newey–West HAC intervals use Bartlett weights, maximum lag 3, small-sample correction and a t reference; lags 1 and 5 are additional sensitivity specifications. The short, highly serially correlated modelled GBD series can limit the validity of HAC inference. Neither HAC intervals nor AR(1) intervals are GBD uncertainty intervals.
- Residual diagnostics include Durbin–Watson, residual autocorrelation, Breusch–Godfrey (lags 1 and 3), Ljung–Box (lag 3), R-squared and log-scale RMSE. The code also fits GLSAR(1) and stationary Gaussian AR(1) error models for sensitivity; the latter uses profile-likelihood intervals with an asymptotic chi-square cutoff and reports whitened-residual diagnostics. Convergence does not establish adequacy.
- Exploratory 2020 breakpoint: separate level and slope changes in a log-linear model; 30 observations before 2020 and four from 2020 onward. HAC Wald comparisons are provided instead of the conventional nested F-test. These comparisons do not establish a COVID-19 effect. All regression-based uncertainty is conditional on the supplied annual point estimates and does not resolve residual dependence or GBD posterior uncertainty.
- SDI: match by location_id and calendar year. Pool both-sex age-standardized country-year observations within each region separately for each outcome. LOWESS: frac=0.30, it=0, delta=0. All constituent countries are shown with distinct colors and markers and identified in each panel's legend. Global estimates (black crosses) and the corresponding subregional estimates (open diamonds) are plotted as comparators but excluded from the fits. The solid black curve represents the country-only LOWESS fit. Expected complete country-year observations per outcome: Central 442, Eastern 238, Western 816. No population weighting or causal interpretation.
- Age-specific analyses: 30–34 through 95+ years, by sex, location and measure. The eight under-30 groups in the original extraction have zero estimates and UI bounds and are excluded from age-specific figures and log-linear APC calculation.

## Outputs

The `results/` directory contains age-standardized APC and diagnostic tables (432 strata), age-specific APC tables (378 regional strata; 6,048 all-location strata), annual age-specific rates, AR(1) sensitivity and 2020 breakpoint diagnostics, SDI matching and LOWESS tables, and a formatted regional age-specific XLSX supplement. Vector PDF outputs include age-specific, annual trend, SDI, residual, ACF and map figures. Table 1 and Tables S1–S3 are provided as CSV. Figure layout is the revised reproducible layout rather than a pixel-identical rendering of the original manuscript figures.

The code does not reproduce IHME's underlying estimation model. Confirm the final statistical interpretation, exact data citation/access information and map attribution before citing the repository in a submitted manuscript.
