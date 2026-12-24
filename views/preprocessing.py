import pandas as pd
import streamlit as st

from modules import cleaning as C
from modules import preprocessing as P
from modules import profiling, state, ui


def render():
    ui.hero("Data Preprocessing", "Prepare the data for machine learning: missing values, encoding, scaling. You choose everything.")
    if not state.require_data():
        return
    df, types = state.work(), state.types()
    ids = profiling.cols_of(types, "id")
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    cats = [c for c in text_cols if types[c] in ("categorical", "boolean")]
    multis = [c for c in text_cols if types[c] == "multi"]
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ids]
    st.caption("Works on a copy of the cleaned data. The cleaned data itself stays untouched.")

    st.markdown("##### 1. Columns to drop")
    drop = st.multiselect("Drop these columns (identifiers and free text are good candidates)", list(df.columns),
                          default=ids + profiling.cols_of(types, "text"))

    st.markdown("##### 2. Missing data")
    rest = [c for c in df.columns if c not in drop]
    left = int(df[rest].isna().sum().sum())
    a, b, c = st.columns(3)
    mode = a.selectbox("Remaining missing values", ["leave as is", "impute", "drop rows"])
    ns = b.selectbox("Numeric strategy", C.NUM_STRATEGIES[:3] + C.NUM_STRATEGIES[5:7], index=1, disabled=mode != "impute")
    cs = c.selectbox("Categorical strategy", ["mode", "constant"], disabled=mode != "impute")
    st.caption(f"{left:,} missing cells remain in the columns you keep.")

    st.markdown("##### 3. Encoding")
    a, b = st.columns(2)
    with a:
        lab = st.multiselect("Label Encoding (category → 0,1,2…)", [c for c in text_cols if c not in drop], default=[],
                             help="Alphabetical order. Best for tree models or when one-hot would create too many columns.")
    with b:
        oh = st.multiselect("One-Hot Encoding (category → 0/1 columns)", [c for c in cats if c not in drop and c not in lab], default=[c for c in cats if c not in drop and c not in lab])
    a, b, c = st.columns(3)
    drop_first = a.checkbox("Drop first dummy (avoids redundancy)", True)
    max_cat = b.number_input("Skip one-hot if more than … categories", 2, 500, 30)
    mh = st.multiselect("Multi-value columns → one 0/1 column per frequent item", [c for c in multis if c not in drop], default=[c for c in multis if c not in drop])
    top_n = c.number_input("Items kept per multi-value column", 3, 50, 15)

    st.markdown("##### 4. Scaling")
    a, b = st.columns([1, 3])
    scaler = a.selectbox("Scaler", ["None", "StandardScaler", "MinMaxScaler"])
    scols = b.multiselect("Columns to scale", [c for c in nums if c not in drop], default=[c for c in nums if c not in drop], disabled=scaler == "None")

    if st.button("Build the preprocessed dataset", type="primary"):
        try:
            work = df.copy()
            keep = [c for c in work.columns if c not in drop]
            if mode == "impute":
                nc = [c for c in keep if pd.api.types.is_numeric_dtype(work[c]) and work[c].isna().any()]
                cc = [c for c in keep if not pd.api.types.is_numeric_dtype(work[c]) and work[c].isna().any()]
                work, _ = C.impute(work, nc, ns, cc, cs)
            elif mode == "drop rows":
                work = work.dropna(subset=keep)
            seps = {c: profiling.multi_sep(work[c]) for c in mh}
            out, rep = P.build(work, drop_cols=drop, label_cols=lab, onehot_cols=oh, onehot_drop_first=drop_first, onehot_max=int(max_cat),
                               multi_cols=mh, multi_seps=seps, multi_top=int(top_n), scaler=scaler, scale_cols=scols)
            st.session_state["processed"], st.session_state["pre_report"] = out.reset_index(drop=True), rep
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")

    out, rep = st.session_state.get("processed"), st.session_state.get("pre_report")
    if out is not None:
        st.divider()
        ui.kpis([("Rows", f"{len(out):,}", f"from {len(df):,}", ui.ACCENT), ("Columns", out.shape[1], f"from {df.shape[1]}", ui.VIOLET),
                 ("Missing cells", f"{int(out.isna().sum().sum()):,}", "", ui.BAD), ("Not numeric yet", len(rep["remaining_text"]), "must be 0 for most models", ui.GOOD)])
        if rep["remaining_text"]:
            st.warning("Still text: " + ", ".join(f"`{c}`" for c in rep["remaining_text"]) + ". Drop or encode them if you plan to train a model.")
        if rep.get("onehot_skipped"):
            st.info("Skipped one-hot (too many categories): " + ", ".join(rep["onehot_skipped"]))
        t1, t2 = st.tabs(["Preview", "Label-encoding maps"])
        with t1:
            ui.table(out.head(20))
        with t2:
            maps = rep.get("label_maps", {})
            if maps:
                col = st.selectbox("Column", list(maps))
                ui.table(pd.DataFrame({"category": list(maps[col]), "code": list(maps[col].values())}), hide_index=True)
            else:
                st.caption("No label encoding was selected.")
        st.success("Ready. Download it from **Export & Download**.")
