"""Session state: the dataset moves through original → working (cleaned) → processed."""
import pandas as pd
import streamlit as st

from . import loader, profiling

MAX_HISTORY = 5


def init():
    defaults = dict(raw=None, work=None, log=[], history=[], ver=0, processed=None, pre_report=None, figs={}, fname="")
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def load(data: bytes, name: str, sheet=None):
    df = loader.read(data, name, sheet)
    st.session_state.update(raw=df, work=df.copy(), log=[], history=[], ver=st.session_state["ver"] + 1,
                            processed=None, pre_report=None, figs={}, fname=name)


def has_data() -> bool:
    return st.session_state.get("work") is not None


def raw() -> pd.DataFrame:
    return st.session_state["raw"]


def work() -> pd.DataFrame:
    return st.session_state["work"]


def commit(df: pd.DataFrame, step: str, detail: str):
    s = st.session_state
    s["history"] = (s["history"] + [(s["work"], list(s["log"]))])[-MAX_HISTORY:]
    new = df.reset_index(drop=True)
    s["log"] = s["log"] + [{"Step": step, "Details": detail, "Rows": len(new), "Columns": new.shape[1],
                            "Missing cells": int(new.isna().sum().sum())}]
    s["work"] = new
    s["ver"] += 1
    s["processed"] = None
    s["flash"] = f"{step}: {detail}"


def undo():
    s = st.session_state
    if s["history"]:
        s["work"], s["log"] = s["history"][-1]
        s["history"] = s["history"][:-1]
        s["ver"] += 1
        s["processed"] = None
        s["flash"] = "Last step undone"


def reset():
    s = st.session_state
    s.update(work=s["raw"].copy(), log=[], history=[], ver=s["ver"] + 1, processed=None, flash="Back to the original data")


def types() -> dict:
    """Column types, cached per user session (never shared between users or files)."""
    ss = st.session_state
    if ss.get("types_ver") != ss["ver"]:
        with st.spinner("Detecting column types…"):
            ss["types"] = profiling.detect_types(work())
        ss["types_ver"] = ss["ver"]
    return ss["types"]


def memo(name, fn):
    """Run a heavy summary once per version of the data."""
    ver = st.session_state["ver"]
    cache = st.session_state.get("memo")
    if cache is None or cache["ver"] != ver:
        cache = st.session_state["memo"] = {"ver": ver}
    if name not in cache:
        cache[name] = fn()
    return cache[name]


def require_data() -> bool:
    if not has_data():
        st.markdown(
            '<div class="start"><h2>Open a dataset to start</h2><p>Choose a CSV or Excel file in the left panel.</p>'
            '<ol><li><b>Check</b> what is missing, repeated or out of range.</li><li><b>Clean</b> it, one logged step at a time.</li>'
            '<li><b>Chart and export</b> the result.</li></ol></div>', unsafe_allow_html=True)
        return False
    return True
