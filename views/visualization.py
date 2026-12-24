import streamlit as st

from modules import charts, profiling, state, ui


def render():
    ui.hero("Visualization", "Pick a chart type and the columns; download it or save it for the report.")
    if not state.require_data():
        return
    df, types = state.work(), state.types()
    view = ui.filter_panel(df, types, "viz")
    nums = [c for c in df.columns if pd_numeric(df, c)]
    cats = [c for c in df.columns if types[c] in ("categorical", "boolean", "text", "numeric_text") or (types[c] == "id" and not pd_numeric(df, c))]
    anyc = [c for c in df.columns if types[c] != "empty"]
    none = ["(none)"]

    kind = st.radio("Chart type", charts.CHART_TYPES, horizontal=True)
    p, ok = {}, True
    a, b, c, d = st.columns(4)
    if kind == "Histogram":
        ok = bool(nums)
        if ok:
            p["x"] = a.selectbox("Column (numeric)", nums)
            p["color"] = b.selectbox("Color by", none + cats)
            p["bins"] = c.slider("Bins", 5, 150, 40)
            p["marginal"] = d.selectbox("Marginal", ["", "box", "violin", "rug"], format_func=lambda v: v or "none")
            p["clip"] = st.checkbox("Ignore the extreme 1% on each side (so a few huge values don't flatten the chart)", True)
    elif kind in ("Bar chart", "Pie chart"):
        p["x"] = a.selectbox("Category column", anyc)
        p["y"] = b.selectbox("Value column (optional)", none + nums)
        p["agg"] = c.selectbox("Aggregation", charts.AGGS if p["y"] != "(none)" else ["count"])
        p["top_n"] = d.slider("Top categories", 3, 40, 12)
        if kind == "Bar chart":
            p["horizontal"] = st.checkbox("Horizontal bars", True)
    elif kind == "Box plot":
        ok = bool(nums)
        if ok:
            p["y"] = a.selectbox("Value (numeric)", nums)
            p["x"] = b.selectbox("Group by (optional)", none + cats)
            p["color"] = c.selectbox("Color by", none + cats)
    elif kind == "Scatter plot":
        ok = len(nums) >= 2
        if ok:
            p["x"] = a.selectbox("X", nums)
            p["y"] = b.selectbox("Y", [n for n in nums if n != p["x"]])
            p["color"] = c.selectbox("Color by", none + cats)
            p["sample"] = d.slider("Max points", 1000, 20000, 5000, 1000)
            p["trend"] = st.checkbox("Show trend line", True)
    elif kind == "Line chart":
        p["x"] = a.selectbox("X axis", anyc)
        p["y"] = b.selectbox("Y (numeric, optional)", none + nums)
        p["agg"] = c.selectbox("Aggregation", ["mean", "median", "sum", "min", "max", "count"])
        p["color"] = d.selectbox("Split lines by", none + cats)
    else:
        ok = len(nums) >= 2
        if ok:
            p["cols"] = st.multiselect("Numeric columns", nums, default=nums[:12])
            p["method"] = st.selectbox("Method", ["pearson", "spearman", "kendall"])
            ok = len(p["cols"]) >= 2
    if not ok:
        st.info("This chart needs more numeric columns than the data currently has (convert text numbers in Data Cleaning).")
        return

    try:
        fig = charts.make(view, kind, p)
        ui.show(fig, 560)
    except Exception as e:
        st.error(f"Could not draw this chart with the selected columns: {e}")
        return

    name = st.text_input("Name for this chart", value=fig.layout.title.text or kind)
    a, b, c, _ = st.columns([1, 1, 1, 3])
    if a.button("Save for the report"):
        st.session_state["figs"][name] = fig
        st.success(f"Saved. {len(st.session_state['figs'])} chart(s) will be included in the report.")
    b.download_button("HTML (interactive)", charts.to_html(fig), f"{name[:40]}.html", "text/html")
    png = charts.to_png(fig)
    if png:
        c.download_button("PNG image", png, f"{name[:40]}.png", "image/png")
    else:
        c.caption("PNG: use the camera icon on the chart")


def pd_numeric(df, c):
    import pandas as pd
    return pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
