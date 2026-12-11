# Flipkart Customer Support: Predicting Dissatisfied Customers (CSAT)

**Video explanation:** https://drive.google.com/file/d/1iZWE77J5KbJG4LwVkJ0GcbM6zWBtic24/view?usp=sharing

## About the project

This is a classification project on 85,907 Flipkart customer support interactions. Each interaction ends with a CSAT score from 1 to 5. Scores of 1 to 3 are treated as *dissatisfied* (17.5% of cases).

The project has two goals:

1. Find what drives low customer satisfaction.
2. Build a model that estimates how risky an interaction is, so supervisors can prioritise follow-ups.

## Key findings

- **Response time matters most.** About 11% of customers are dissatisfied when we reply within 5 minutes, and about 40% after more than 24 hours.
- **Email is the weakest channel:** 26.5% dissatisfied, against about 17% for calls.
- **Issue type matters.** Cancellation, product-query and order-related issues do worse than returns and payments.
- **Teams differ.** Supervisor teams range from 12.6% to 36.9% dissatisfied, and trainee agents do slightly worse.

## Model results

Three models were compared: Logistic Regression, Random Forest and Gradient Boosting (the two tree models were also tuned).

| Final model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Gradient Boosting | 0.705 | 0.619 | 0.291 | 0.396 |

The riskiest 20% of cases flagged by the model contain about 40% of all dissatisfied customers. Exact scores can differ by about 0.001 between scikit-learn versions.

## Repository contents

| File or folder | What it is |
|---|---|
| `Flipkart_CSAT_Project.ipynb` | The full analysis: data exploration, cleaning, features, models and conclusions |
| `Customer_support_data.csv` | The raw dataset (needed only to run the notebook) |
| `Flipkart_CSAT_Dashboard/` | The interactive dashboard: `app.py`, `dashboard_data.csv` (processed data), `prepare_data.py` (rebuilds it from the raw data), the saved model and its result files |

## How to run

**Notebook:** open `Flipkart_CSAT_Project.ipynb` in Google Colab (upload it at colab.research.google.com), add `Customer_support_data.csv` to the Colab files panel, and choose Runtime → Run all.

**Dashboard:**

```
cd Flipkart_CSAT_Dashboard
pip install -r requirements.txt
streamlit run app.py
```

The folder already includes `dashboard_data.csv`. If it is missing, the app builds it from `Customer_support_data.csv` when that file is in the same folder.

If your scikit-learn version differs from the one that saved the model, the dashboard trains the model again on the first start (up to 30 seconds).

## Important note

Response time is only known after an agent replies. So the model is meant for prioritising follow-ups once a reply exists. It does not predict dissatisfaction before the response happens.

## Limitations

- The data is effectively one month (99.7% of cases are from August 2023).
- The results show association, not cause.
- Important information such as handling time and whether the issue was resolved is missing or empty in the data.

## Author

Thrisha
