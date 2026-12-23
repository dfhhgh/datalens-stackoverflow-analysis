"""
Automated Data Analysis & Visualization Platform (Streamlit)

Upload any CSV / Excel file → explore, clean, analyse, visualise, preprocess, export.
No column name is hard-coded: everything is detected from the uploaded data.

Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Data Analysis Platform", layout="wide")

from modules import loader, state, ui  # noqa: E402
from views import cleaning, dashboard, eda, explorer, export, preprocessing, visualization  # noqa: E402


@st.cache_data(show_spinner=False, max_entries=3)
def sheets(data: bytes, name: str) -> list:
    return loader.sheet_names(data, name)


def sidebar():
    st.sidebar.subheader("Dataset")
    up = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "txt", "tsv", "xlsx", "xls", "xlsm"])
    if up is None:
        st.sidebar.caption("Any dataset works: no code changes needed.")
        return
    data = up.getvalue()
    sheet = None
    try:
        names = sheets(data, up.name)
        if len(names) > 1:
            sheet = st.sidebar.selectbox("Sheet", names)
        key = f"{up.name}:{up.size}:{sheet}"
        if st.session_state.get("file_key") != key:
            state.load(data, up.name, sheet)
            st.session_state["file_key"] = key
    except Exception as e:
        st.sidebar.error(f"Could not read the file: {e}")
        return
    df = state.work()
    st.sidebar.success(f"**{up.name}**\n\n{df.shape[0]:,} rows × {df.shape[1]} columns")


def main():
    state.init()
    ui.setup()
    sidebar()
    st.navigation({
        "Understand": [
            st.Page(dashboard.render, title="Dashboard", default=True),
            st.Page(explorer.render, title="Data Explorer", url_path="explorer"),
        ],
        "Prepare": [
            st.Page(cleaning.render, title="Data Cleaning", url_path="cleaning"),
            st.Page(preprocessing.render, title="Preprocessing", url_path="preprocessing"),
        ],
        "Analyse": [
            st.Page(eda.render, title="EDA", url_path="eda"),
            st.Page(visualization.render, title="Visualization", url_path="visualization"),
        ],
        "Share": [
            st.Page(export.render, title="Export", url_path="export"),
        ],
    }, position="sidebar").run()


main()
