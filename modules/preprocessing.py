"""Encoding and scaling (all configurable from the UI)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def label_encode(df, cols):
    df = df.copy()
    maps = {}
    for c in cols:
        cats = sorted(df[c].dropna().astype(str).unique())
        m = {v: i for i, v in enumerate(cats)}
        df[c] = df[c].astype(str).map(m).where(df[c].notna())
        maps[c] = m
    return df, maps


def one_hot(df, cols, drop_first=True, max_categories=30):
    skipped = [c for c in cols if df[c].nunique() > max_categories]
    use = [c for c in cols if c not in skipped]
    out = pd.get_dummies(df, columns=use, drop_first=drop_first, dtype=int) if use else df.copy()
    return out, skipped


def multi_hot(df, cols, seps, top_n=15):
    df = df.copy()
    added = 0
    for c in cols:
        items = df[c].dropna().astype(str).str.split(seps[c]).explode().str.strip()
        top = items.value_counts().head(top_n).index
        lists = df[c].fillna("").astype(str).str.split(seps[c]).map(lambda xs: {x.strip() for x in xs})
        for t in top:
            df[f"{c}__{t}"] = lists.map(lambda s, t=t: int(t in s))
            added += 1
        df = df.drop(columns=[c])
    return df, added


def scale(df, cols, method):
    df = df.copy()
    if not cols:
        return df
    sc = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    df[cols] = sc.fit_transform(X)
    return df


def build(df, *, drop_cols, label_cols, onehot_cols, onehot_drop_first, onehot_max, multi_cols, multi_seps, multi_top,
          scaler, scale_cols):
    """Returns (processed_df, report dict)."""
    rep = {}
    out = df.drop(columns=[c for c in drop_cols if c in df.columns])
    label_cols = [c for c in label_cols if c in out.columns]
    onehot_cols = [c for c in onehot_cols if c in out.columns]
    multi_cols = [c for c in multi_cols if c in out.columns]
    if label_cols:
        out, rep["label_maps"] = label_encode(out, label_cols)
    if onehot_cols:
        before = out.shape[1]
        out, rep["onehot_skipped"] = one_hot(out, onehot_cols, onehot_drop_first, onehot_max)
        rep["onehot_added"] = out.shape[1] - before
    if multi_cols:
        out, rep["multi_added"] = multi_hot(out, multi_cols, multi_seps, multi_top)
    if scaler != "None":
        sc = [c for c in scale_cols if c in out.columns]
        out = scale(out, sc, scaler)
        rep["scaled"] = sc
    rep["remaining_text"] = [c for c in out.columns if not pd.api.types.is_numeric_dtype(out[c])]
    return out, rep
