"""Builds dashboard_data.csv from the raw Customer_support_data.csv.
Same steps as the notebook (sections 3 to 7), so the dashboard numbers match.

Run by hand:  python prepare_data.py
(app.py also calls this automatically if dashboard_data.csv is missing.)"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TENURE_ORDER = ['On Job Training', '0-30', '31-60', '61-90', '>90']
KEEP = ['channel_name', 'category', 'Sub-category', 'Product_category', 'Tenure Bucket', 'Agent Shift', 'Supervisor',
        'Manager', 'response_mins', 'Item_price', 'order_lag_days', 'report_hour', 'report_weekday',
        'has_order_details', 'tenure_rank', 'CSAT Score', 'low_csat']


def find_raw_file(folder=HERE):
    """Find the raw data file whatever the capital letters in its name, even inside a sub-folder."""
    for p in sorted(Path(folder).rglob('*.csv')):
        if p.is_file() and p.name.lower().startswith('customer_support_data'):
            return p
    return None


def build_dashboard_data(raw_path):
    d = pd.read_csv(raw_path)
    for c in ['Issue_reported at', 'issue_responded', 'order_date_time']:
        d[c] = pd.to_datetime(d[c], format='%d/%m/%Y %H:%M', errors='coerce')
    d['response_mins'] = (d['issue_responded'] - d['Issue_reported at']).dt.total_seconds() / 60
    d['order_lag_days'] = (d['Issue_reported at'] - d['order_date_time']).dt.total_seconds() / 86400
    d['report_hour'] = d['Issue_reported at'].dt.hour
    d['low_csat'] = (d['CSAT Score'] <= 3).astype(int)

    # cleaning
    d.loc[d['response_mins'] < 0, 'response_mins'] = np.nan
    d.loc[d['order_lag_days'] < 0, 'order_lag_days'] = np.nan
    for c in ['response_mins', 'Item_price', 'order_lag_days']:
        d[c] = d[c].clip(upper=d[c].quantile(0.99))
    d['Product_category'] = d['Product_category'].fillna('Not available')
    rare = d['Sub-category'].value_counts()
    rare = rare[rare < 300].index
    d['Sub-category'] = d['Sub-category'].where(~d['Sub-category'].isin(rare), 'Other')

    # features
    d['report_weekday'] = d['Issue_reported at'].dt.day_name()
    d['has_order_details'] = d['Item_price'].notna().astype(int)
    d['tenure_rank'] = d['Tenure Bucket'].map({t: i for i, t in enumerate(TENURE_ORDER)})
    return d[KEEP]


if __name__ == '__main__':
    raw = find_raw_file()
    if raw is None:
        raise SystemExit('Put Customer_support_data.csv in this folder first.')
    out = build_dashboard_data(raw)
    out.to_csv(HERE / 'dashboard_data.csv', index=False)
    print('Saved dashboard_data.csv with', len(out), 'rows')
