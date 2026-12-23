"""Automatic column-type detection and data-quality diagnostics (no hard-coded column names)."""
import re
import warnings

import numpy as np
import pandas as pd

MISSING_TOKENS = ["", "na", "n/a", "nan", "null", "none", "nil", "unknown", "missing", "not specified",
                  "unspecified", "undefined", "not available", "unknown_category", "-", "--", "?"]
MULTI_SEPS = [";", "|"]

# kinds: numeric, numeric_text, datetime, boolean, multi, categorical, text, id, empty
NUMERIC_KINDS = ("numeric",)
CATEGORICAL_KINDS = ("categorical", "boolean")


def _str(s: pd.Series) -> pd.Series:
    return s.dropna().astype(str).str.strip()


def detect_types(df: pd.DataFrame) -> dict:
    out, n = {}, len(df)
    first = ~df.duplicated()  # repeated rows must not hide an identifier
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = "boolean"
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            out[c] = "datetime"
            continue
        nn = s.dropna()
        if nn.empty:
            out[c] = "empty"
            continue
        name = str(c).strip()
        id_name = bool(re.search(r"(^id$|[_ ]id$|^index$)", name.lower()) or re.search(r"[a-z](Id|ID)$", name))
        if pd.api.types.is_numeric_dtype(s):
            uniq = nn.nunique()
            u = s[first].dropna()
            if len(nn) > 20 and u.is_unique and (nn % 1 == 0).all() and (id_name or len(u) == first.sum()):
                out[c] = "id"
            elif uniq == 2:
                out[c] = "categorical" if set(nn.unique()) <= {0, 1} else "numeric"
            else:
                out[c] = "numeric"
            continue
        v = _str(s)
        if id_name and len(v) > 20 and v.nunique() / len(v) >= 0.9:  # e.g. "12544", "12544_DUP"
            out[c] = "id"
            continue
        sample = v.sample(3000, random_state=0) if len(v) > 3000 else v
        if pd.to_numeric(sample, errors="coerce").notna().mean() >= 0.8:
            out[c] = "numeric_text"
            continue
        multi = next((sep for sep in MULTI_SEPS if sample.str.contains(re.escape(sep)).mean() >= 0.2), None)
        if multi:
            out[c] = "multi"
            continue
        if sample.str.contains(r"\d").mean() >= 0.9 and sample.str.len().median() >= 6:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ok = pd.to_datetime(sample.head(300), errors="coerce", format="mixed").notna().mean()
                except Exception:
                    ok = 0
            if ok >= 0.9:
                out[c] = "datetime"
                continue
        uniq = v.nunique()
        if len(v) > 20 and uniq / len(v) >= 0.95:
            out[c] = "id"
        elif uniq <= max(50, 0.05 * n):
            out[c] = "categorical"
        else:
            out[c] = "text"
    return out


def cols_of(types: dict, *kinds) -> list:
    return [c for c, k in types.items() if k in kinds]


def multi_sep(s: pd.Series) -> str:
    v = _str(s)
    return next((sep for sep in MULTI_SEPS if v.str.contains(re.escape(sep)).mean() >= 0.2), ";")


# ── diagnostics ──────────────────────────────────────────────────────────────
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    out = pd.DataFrame({"column": m.index, "missing": m.values, "missing_pct": (m.values / max(len(df), 1) * 100).round(2)})
    return out.sort_values("missing", ascending=False).reset_index(drop=True)


def hidden_missing(df: pd.DataFrame, tokens=MISSING_TOKENS) -> pd.Series:
    """Cells that are not NaN but mean 'no data' (e.g. 'unknown', 'N/A')."""
    tokens = {t.lower() for t in tokens}
    res = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        v = s.dropna().astype(str).str.strip().str.lower()
        k = int(v.isin(tokens).sum())
        if k:
            res[c] = k
    return pd.Series(res, dtype="int64").sort_values(ascending=False)


def text_inconsistency(df: pd.DataFrame, types: dict) -> pd.DataFrame:
    rows = []
    for c in cols_of(types, "categorical", "text", "multi", "numeric_text"):
        v = df[c].dropna().astype(str)
        if v.empty:
            continue
        spaces = int((v != v.str.strip()).sum())
        s = v.str.strip()
        variants = int(s.nunique() - s.str.lower().nunique())
        if spaces or variants:
            rows.append({"column": c, "values with extra spaces": spaces, "case variants to merge": variants})
    return pd.DataFrame(rows, columns=["column", "values with extra spaces", "case variants to merge"])


def near_dup_mask(df, subset, min_filled=0.5):
    """Rows repeating another row on `subset`, ignoring rows that are mostly empty (those match by chance)."""
    filled = df[subset].notna().mean(axis=1) >= min_filled
    return df.duplicated(subset=subset) & filled


def duplicate_summary(df: pd.DataFrame, types: dict) -> dict:
    exact = int(df.duplicated().sum())
    id_cols = cols_of(types, "id")
    subset = [c for c in df.columns if c not in id_cols]
    near = 0
    if id_cols and subset:
        near = max(int(near_dup_mask(df, subset).sum()) - exact, 0)
    return {"exact": exact, "near": near, "id_cols": id_cols, "subset": subset,
            "dup_ids": {c: int(df[c].duplicated().sum()) for c in id_cols}}


def iqr_bounds(x: pd.Series, k: float = 1.5):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_summary(df: pd.DataFrame, types: dict, k: float = 1.5) -> pd.DataFrame:
    rows = []
    for c in cols_of(types, "numeric", "numeric_text"):
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if x.nunique() < 3:
            continue
        lo, hi = iqr_bounds(x, k)
        n_out = int(((x < lo) | (x > hi)).sum())
        rows.append({"column": c, "min": x.min(), "max": x.max(), "lower bound": lo, "upper bound": hi,
                     "outliers": n_out, "outliers_pct": round(n_out / len(x) * 100, 2)})
    return pd.DataFrame(rows, columns=["column", "min", "max", "lower bound", "upper bound", "outliers", "outliers_pct"])


def quality_score(df: pd.DataFrame, types: dict) -> dict:
    n, m = len(df), max(df.shape[1], 1)
    cells = max(n * m, 1)
    completeness = 100 * (1 - df.isna().sum().sum() / cells)
    d = duplicate_summary(df, types)
    uniqueness = 100 * (1 - (d["exact"] + d["near"]) / max(n, 1))
    out = outlier_summary(df, types)
    num_cells = max(sum(df[c].notna().sum() for c in out["column"]), 1) if len(out) else 1
    validity = 100 * (1 - (out["outliers"].sum() / num_cells if len(out) else 0))
    hid = hidden_missing(df).sum()
    ti = text_inconsistency(df, types)
    bad = hid + (ti.iloc[:, 1:].sum().sum() if len(ti) else 0)
    consistency = 100 * (1 - bad / cells)
    parts = {"Completeness": completeness, "Uniqueness": uniqueness, "Validity (IQR)": validity, "Consistency": consistency}
    parts = {k: float(np.clip(v, 0, 100)) for k, v in parts.items()}
    parts["Overall"] = float(np.mean(list(parts.values())))
    return parts
