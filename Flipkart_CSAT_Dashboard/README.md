# Flipkart CSAT dashboard

Keep ALL files in this one folder (do not put it inside another folder of the same name).

1. Put `Customer_support_data.csv` (the raw data) in this folder.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

The first start creates `dashboard_data.csv` by itself from the raw file (a few seconds).
You can also create it by hand with `python prepare_data.py`.
If a `dashboard_data` file is already here (`.csv`, `.csv.gz`, no extension, or inside a folder), it is found and used.
If nothing is found, the app shows the folder it is running from and the files it sees there.

If your scikit-learn version differs from the one that saved the model (1.6.1), the first start takes up to 30 seconds while the model is trained again.
