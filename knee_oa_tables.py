import argparse
from pathlib import Path
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from knee_oa_analysis import AGES


def main(out):
    data = pd.read_csv(out / 'age_specific_rates_APC_subregions.csv')
    assert len(data) == 378
    keys = ['location_name', 'sex_name', 'age_name', 'rate_1990', 'UI_low_1990', 'UI_high_1990', 'rate_2023', 'UI_low_2023', 'UI_high_2023', 'endpoint_change_pct', 'APC', 'HAC_CI_low', 'HAC_CI_high']
    headers = ['Region', 'Sex', 'Age group', '1990 rate', '1990 UI lower', '1990 UI upper', '2023 rate', '2023 UI lower', '2023 UI upper', '1990–2023 change (%)', 'APC (%)', 'Approx. HAC CI lower', 'Approx. HAC CI upper']
    data['sex_order'] = data.sex_name.map({'Both': 0, 'Female': 1, 'Male': 2})
    data['age_order'] = data.age_name.map({a: i for i, a in enumerate(AGES)})
    with pd.ExcelWriter(out / 'Age_specific_rates_APC_Supplement.xlsx', engine='openpyxl') as writer:
        pd.DataFrame([
            ('Scope', 'GBD 2023 knee osteoarthritis, three European subregions, 14 age groups aged 30 years and older.'),
            ('Rates', 'Per 100,000; 95% UI bounds are from GBD.'),
            ('APC', 'Descriptive OLS log-linear slope: 100 × (exp(slope) − 1).'),
            ('Intervals', 'Approximate conditional Newey–West HAC 95% intervals, Bartlett weights, lag 3, small-sample correction and t reference.'),
            ('Interpretation', 'HAC intervals are exploratory; persistent serial dependence and unpropagated GBD draw-level uncertainty limit inference.')
        ], columns=['Item', 'Definition']).to_excel(writer, sheet_name='Read me', index=False)
        for m in ['Prevalence', 'Incidence', 'YLDs']:
            a = data[data.measure == m].sort_values(['location_id', 'sex_order', 'age_order'])[keys]
            assert len(a) == 126
            a.columns = headers
            a.to_excel(writer, sheet_name=m, index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = 'D2' if ws.title != 'Read me' else 'A2'
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='173B54')
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            ws.row_dimensions[1].height = 32
            if ws.title == 'Read me':
                ws.column_dimensions['A'].width = 23
                ws.column_dimensions['B'].width = 100
                for row in ws.iter_rows(min_row=2):
                    row[1].alignment = Alignment(wrap_text=True, vertical='center')
                    ws.row_dimensions[row[1].row].height = 40
            else:
                for i in range(1, 14):
                    ws.column_dimensions[get_column_letter(i)].width = 22 if i == 1 else 17
                for row in ws.iter_rows(min_row=2, min_col=4, max_col=13):
                    for cell in row:
                        cell.number_format = '#,##0.00' if cell.column <= 10 else '0.000'
    print('Created Age_specific_rates_APC_Supplement.xlsx')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    main(a.out)
