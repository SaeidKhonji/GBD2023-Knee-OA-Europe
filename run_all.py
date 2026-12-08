import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=ROOT / 'rawdata')
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    args = p.parse_args()
    inp, out = args.input.resolve(), args.out.resolve()
    for metric in ('Rate', 'Number'):
        if len(list(inp.glob(f'Knee OA_{metric}*.zip'))) != 1:
            p.error(f'Place exactly one Knee OA_{metric}*.zip in {inp}')
    for name in ('SDI_GBD2023.csv', 'countries_with_ids.geojson'):
        if not (inp / name).is_file():
            p.error(f'Missing {inp / name}')
    out.mkdir(parents=True, exist_ok=True)
    for script in ['knee_oa_analysis.py', 'knee_oa_ar1_sensitivity.py', 'knee_oa_figures.py', 'knee_oa_tables.py']:
        cmd = [sys.executable, str(ROOT / script), '--out', str(out)]
        if script != 'knee_oa_tables.py':
            cmd += ['--input', str(inp)]
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
