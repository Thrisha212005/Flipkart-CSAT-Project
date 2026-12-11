"""Flipkart customer support: CSAT dashboard.   Run with:  streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

HERE = Path(__file__).parent
BLUE, ORANGE = '#3d5a80', '#ee6c4d'
BUCKETS = ['<5 min', '5-30 min', '30-60 min', '1-4 hrs', '4-24 hrs', '>24 hrs']

st.set_page_config(page_title='Flipkart CSAT Dashboard', layout='wide')


def show(chart):
    """Draw an altair chart (works on older and newer streamlit versions)."""
    try:
        st.altair_chart(chart, width='stretch')
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def find_dashboard_file():
    """Find the dashboard data however it was unzipped (dashboard_data.csv, .csv.gz, no extension, or inside a folder).
    If nothing is found, build it from the raw data file."""
    from prepare_data import build_dashboard_data, find_raw_file
    found = sorted(p for p in HERE.rglob('dashboard_data*') if p.is_file())
    found.sort(key=lambda p: p.suffix not in ('.csv', '.gz', ''))
    if found:
        return found[0]
    raw = find_raw_file(HERE)
    if raw is None:
        names = sorted(p.name for p in HERE.iterdir())
        st.error('The data file was not found.\n\nThis app is running from: ' + str(HERE) +
                 '\n\nFiles in that folder: ' + ', '.join(names) +
                 '\n\nPut Customer_support_data.csv or dashboard_data.csv in that folder and restart the app.')
        st.stop()
    with st.spinner('Building dashboard_data.csv from the raw data (only once)...'):
        build_dashboard_data(raw).to_csv(HERE / 'dashboard_data.csv', index=False)
    return HERE / 'dashboard_data.csv'


def read_table(path):
    """Read a csv even if it is gzip-compressed or has no proper extension."""
    with open(path, 'rb') as fh:
        gz = fh.read(2) == b'\x1f\x8b'
    return pd.read_csv(path, compression='gzip' if gz else None)


@st.cache_data
def load_data():
    d = read_table(find_dashboard_file())
    d['response_bucket'] = pd.cut(d['response_mins'], [0, 5, 30, 60, 240, 1440, np.inf],
                                  include_lowest=True, labels=BUCKETS).astype(str)
    return d


@st.cache_data
def load_meta():
    return json.load(open(HERE / 'model_meta.json'))


def train_model(d, meta):
    """Train the same model again from dashboard_data.csv (used when the saved model does not fit this scikit-learn version)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    num, cat = meta['num_features'], meta['cat_features']
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', MinMaxScaler())]), num),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Missing')),
                          ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=30, sparse_output=False))]), cat)])
    pipe = Pipeline([('prep', prep), ('model', HistGradientBoostingClassifier(class_weight='balanced', random_state=42))])
    return pipe.fit(d[num + cat], d['low_csat'])


@st.cache_resource(show_spinner='Preparing the model for your scikit-learn version (up to 30 seconds, only once)...')
def load_model(_d, _meta):
    """Use the saved model if scikit-learn has the same version, otherwise train it again.
    Returns the model and the score limits for the Medium and High risk levels."""
    if _meta.get('sklearn_version') == sklearn.__version__:
        try:
            return joblib.load(HERE / 'csat_model.joblib'), (_meta['risk_medium'], _meta['risk_high'])
        except Exception:
            pass
    model = train_model(_d, _meta)
    scores = model.predict_proba(_d[_meta['num_features'] + _meta['cat_features']])[:, 1]
    return model, (float(np.quantile(scores, 0.5)), float(np.quantile(scores, 0.8)))


def rate_chart(data, col, order=None, horizontal=False, min_cases=0, height=280, color=BLUE):
    """Bar chart of % dissatisfied per group, with the average as a dashed line."""
    g = data.groupby(col)['low_csat'].agg(['mean', 'size']).reset_index()
    g.columns = ['group', 'rate', 'cases']
    g['rate'] = g['rate'] * 100
    g = g[g['cases'] >= min_cases]
    avg = pd.DataFrame({'v': [data['low_csat'].mean() * 100]})
    tip = ['group', alt.Tooltip('rate:Q', title='% dissatisfied', format='.1f'), 'cases']
    if horizontal:
        bars = alt.Chart(g).mark_bar(color=color).encode(y=alt.Y('group:N', sort=order or '-x', title=None),
                                                         x=alt.X('rate:Q', title='% dissatisfied'), tooltip=tip)
        line = alt.Chart(avg).mark_rule(color=ORANGE, strokeDash=[5, 3]).encode(x='v:Q')
    else:
        bars = alt.Chart(g).mark_bar(color=color).encode(x=alt.X('group:N', sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                                                         y=alt.Y('rate:Q', title='% dissatisfied'), tooltip=tip)
        line = alt.Chart(avg).mark_rule(color=ORANGE, strokeDash=[5, 3]).encode(y='v:Q')
    return (bars + line).properties(height=height)


data, meta = load_data(), load_meta()
model, (risk_medium, risk_high) = load_model(data, meta)

# ---------------------------------------------------------------- sidebar filters
st.sidebar.title('Filters')
channels = st.sidebar.multiselect('Channel', sorted(data['channel_name'].unique()), default=sorted(data['channel_name'].unique()))
cats = st.sidebar.multiselect('Issue category', sorted(data['category'].unique()), default=sorted(data['category'].unique()))
shifts = st.sidebar.multiselect('Agent shift', sorted(data['Agent Shift'].unique()), default=sorted(data['Agent Shift'].unique()))
tenures = st.sidebar.multiselect('Agent tenure', meta['tenure_order'], default=meta['tenure_order'])
st.sidebar.caption('Dissatisfied = CSAT score of 1 to 3.')

f = data[data['channel_name'].isin(channels) & data['category'].isin(cats) &
         data['Agent Shift'].isin(shifts) & data['Tenure Bucket'].isin(tenures)]

st.title('Flipkart customer support: CSAT dashboard')
if f.empty:
    st.warning('No interactions match these filters. Please widen them in the sidebar.')
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric('Interactions', f'{len(f):,}')
k2.metric('Average CSAT', f"{f['CSAT Score'].mean():.2f} / 5")
k3.metric('% dissatisfied', f"{f['low_csat'].mean() * 100:.1f}%")
k4.metric('Median response time', f"{f['response_mins'].median():.0f} min")

tab_over, tab_drv, tab_model, tab_pred = st.tabs(['Overview', 'What drives CSAT', 'Model', 'Predict a case'])

# ---------------------------------------------------------------- Overview
with tab_over:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('CSAT score distribution')
        dist = f['CSAT Score'].value_counts(normalize=True).sort_index().mul(100).reset_index()
        dist.columns = ['score', 'share']
        show(alt.Chart(dist).mark_bar(color=BLUE).encode(
            x=alt.X('score:O', title='CSAT score', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('share:Q', title='% of interactions')).properties(height=280))
    with c2:
        st.subheader('% dissatisfied by channel')
        show(rate_chart(f, 'channel_name'))
    st.caption('The dashed orange line is the average dissatisfaction rate of the current selection.')

# ---------------------------------------------------------------- Drivers
with tab_drv:
    st.subheader('By response time')
    show(rate_chart(f.dropna(subset=['response_mins']), 'response_bucket', order=BUCKETS, color=ORANGE))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('By issue category')
        show(rate_chart(f, 'category', horizontal=True, min_cases=100, height=340))
    with c2:
        st.subheader('By product category')
        prod = f[f['Product_category'] != 'Not available']
        if prod.empty:
            st.info('No order-linked issues in this selection.')
        else:
            show(rate_chart(prod, 'Product_category', horizontal=True, min_cases=100, height=340))
    c3, c4 = st.columns(2)
    with c3:
        st.subheader('By agent tenure')
        show(rate_chart(f, 'Tenure Bucket', order=meta['tenure_order']))
    with c4:
        st.subheader('By agent shift')
        show(rate_chart(f, 'Agent Shift'))
    st.subheader('By supervisor team (300+ cases)')
    if (f['Supervisor'].value_counts() >= 300).any():
        show(rate_chart(f, 'Supervisor', horizontal=True, min_cases=300, height=500))
    else:
        st.info('No supervisor team has 300 cases in this selection.')
    st.caption('Categories with fewer than 100 cases are hidden.')

# ---------------------------------------------------------------- Model
with tab_model:
    m = meta['metrics']
    st.subheader(f"Final model: {meta['best_model']}")
    a, b, c, d = st.columns(4)
    a.metric('ROC-AUC', m['ROC-AUC']); b.metric('Recall', m['Recall']); c.metric('Precision', m['Precision']); d.metric('F1', m['F1'])
    st.subheader('All models compared')
    st.dataframe(pd.read_csv(HERE / 'model_results.csv', index_col=0))
    st.subheader('What the model relies on')
    imp = pd.read_csv(HERE / 'feature_importance.csv', index_col=0)['importance'].clip(lower=0).reset_index()
    imp.columns = ['feature', 'importance']
    show(alt.Chart(imp).mark_bar(color=BLUE).encode(
        y=alt.Y('feature:N', sort='-x', title=None), x=alt.X('importance:Q', title='Drop in ROC-AUC when shuffled')).properties(height=340))

# ---------------------------------------------------------------- Predict
with tab_pred:
    st.subheader('Estimate the risk for one interaction')
    st.caption('Use this once an agent has replied: response time is part of the input, so it helps prioritise follow-ups but cannot predict before the response.')
    opt = meta['options']
    with st.form('predict_form'):
        c1, c2, c3 = st.columns(3)
        channel = c1.selectbox('Channel', opt['channel_name'], index=opt['channel_name'].index('Inbound'))
        sub = c1.selectbox('Sub-category', opt['Sub-category'])
        linked = c1.checkbox('Linked to an order')
        product = c1.selectbox('Product category (if linked)', [p for p in opt['Product_category'] if p != 'Not available'])
        resp = c2.number_input('Response time (minutes)', 0, 3000, 30)
        price = c2.number_input('Item price in Rs (if linked)', 0, 100000, 1000)
        lag = c2.number_input('Days since the order (if linked)', 0, 260, 5)
        hour = c2.slider('Hour the issue was reported', 0, 23, 15)
        weekday = c3.selectbox('Weekday', opt['report_weekday'])
        shift = c3.selectbox('Agent shift', opt['Agent Shift'], index=opt['Agent Shift'].index('Morning'))
        tenure = c3.selectbox('Agent tenure', meta['tenure_order'], index=len(meta['tenure_order']) - 1)
        supervisor = c3.selectbox('Supervisor', opt['Supervisor'])
        go = st.form_submit_button('Estimate risk')

    if go:
        def build(minutes):
            row = {'response_mins': minutes, 'Item_price': price if linked else np.nan,
                   'order_lag_days': lag if linked else np.nan, 'report_hour': hour, 'has_order_details': int(linked),
                   'tenure_rank': meta['tenure_order'].index(tenure), 'channel_name': channel, 'Sub-category': sub,
                   'Product_category': product if linked else 'Not available', 'Agent Shift': shift,
                   'Supervisor': supervisor, 'Manager': meta['supervisor_manager'][supervisor], 'report_weekday': weekday}
            return pd.DataFrame([row])[meta['num_features'] + meta['cat_features']]

        score = float(model.predict_proba(build(resp))[0, 1])
        if score >= risk_high:
            level, box, msg = 'High', st.error, 'In the riskiest 20% of past interactions.'
        elif score >= risk_medium:
            level, box, msg = 'Medium', st.warning, 'Above the middle of past interactions.'
        else:
            level, box, msg = 'Low', st.success, 'In the safer half of past interactions.'
        r1, r2 = st.columns([1, 2])
        r1.metric('Risk score', f'{score * 100:.0f} / 100')
        r1.progress(min(max(score, 0.0), 1.0))
        box(f'**{level} risk.** {msg}')
        st.caption('The score ranks cases; it is not a literal probability (the model uses balanced classes).')

        if resp > 5:
            quick = float(model.predict_proba(build(5))[0, 1])
            st.write(f'If we had replied within 5 minutes, the risk score would be about **{quick * 100:.0f}** (model estimate).')
        if resp > 60:
            st.write('- The reply was slow (over an hour). Respond now and apologise for the wait.')
        if channel == 'Email':
            st.write('- Email has the highest dissatisfaction. Send a personal reply, not a template.')
        if tenure == 'On Job Training':
            st.write('- The agent is in training. Ask an experienced agent to review the case.')
        if level == 'High':
            st.write('- Flag this case for a supervisor follow-up.')
