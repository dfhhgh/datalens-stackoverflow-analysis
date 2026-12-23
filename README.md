# Automated Data Analysis & Visualization Platform

A Streamlit app that analyses **any** CSV / Excel dataset without changing the code.
No column name is hard-coded: column types are detected automatically from the uploaded data.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then upload a file from the sidebar (CSV, XLSX, XLS; pick a sheet if the workbook has several).

## Pages
| Page | What it does |
|---|---|
| Dashboard | KPIs, data-quality score, detected types, missing values, automatic insights |
| Data Explorer | shape, dtypes, first/last/random rows, numeric & categorical columns, describe, per-column profile, row filters |
| Data Cleaning | missing values (visible + hidden), text standardization, type conversion, duplicates (exact + near), outliers (IQR / custom range), undo / reset, log |
| EDA | mean/median/mode/std/min/max, frequency (also for multi-value cells), group-by, correlation, relationship between two columns (+ statistical tests) |
| Visualization | histogram, bar, pie, box, scatter, line, correlation heatmap; user picks columns; download HTML/PNG; save for report |
| Preprocessing | drop columns, missing data, Label / One-Hot / multi-hot encoding, StandardScaler / MinMaxScaler |
| Export | cleaned CSV / Excel, preprocessed CSV, HTML + PDF analysis report, all saved charts (ZIP) |

## Code layout
```
app.py                 navigation + file upload
modules/               logic (no Streamlit widgets): loader, profiling, cleaning, eda, charts, preprocessing, report, state, ui
views/                 one file per page
.streamlit/config.toml light theme
```

## Notes
* PNG export of charts uses `kaleido==0.2.1` (pinned with `plotly<6`). If it is missing, use the camera icon on any chart.
* Everything runs on the cleaned copy kept in the session; the uploaded file is never modified.

