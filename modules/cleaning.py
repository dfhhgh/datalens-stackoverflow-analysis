"""Cleaning operations. Every function takes a DataFrame and returns (new_df, human-readable detail)."""
import numpy as np
import pandas as pd

from .profiling import iqr_bounds


def standardize_text(df, cols, strip=True, case="lower"):
    df = df.copy()
    changed = 0
    for c in cols:
        s = df[c]
        m = s.notna()
        old = s[m].astype(str)
        v = old.str.strip() if strip else old
        v = {"lower": v.str.lower(), "upper": v.str.upper(), "title": v.str.title()}.get(case, v)
        changed += int((v != old).sum())
        col = s.astype(object).copy()
        col[m] = v.values
        df[c] = col
    return df, f"{len(cols)} columns, strip={strip}, case={case}, {changed:,} values changed"


def tokens_to_nan(df, cols, tokens):
    df = df.copy()
    tokens = {t.strip().lower() for t in tokens}
    total = 0
    for c in cols:
        s = df[c]
        mask = s.notna() & s.astype(str).str.strip().str.lower().isin(tokens)
        total += int(mask.sum())
        df[c] = s.mask(mask)
    return df, f"{total:,} cells turned into NaN ({', '.join(sorted(tokens)[:6])}…)"


def to_numeric(df, cols, extract=False, strip_commas=True):
    df = df.copy()
    lost = 0
    for c in cols:
        s = df[c]
        v = s.astype(str).str.strip().where(s.notna())
        words = v.str.lower()
        yes_no = {"yes": "1", "y": "1", "true": "1", "no": "0", "n": "0", "false": "0"}
        # a 0/1 column that also spells some answers as words
        if words[words.isin(["0", "1"])].size and words.isin(yes_no).any():
            v = v.where(~words.isin(yes_no), words.map(yes_no))
        if strip_commas:
            v = v.str.replace(",", "", regex=False)
        if extract:
            v = v.str.extract(r"(-?\d+\.?\d*)")[0]
        new = pd.to_numeric(v, errors="coerce")
        lost += int((new.isna() & s.notna()).sum())
        df[c] = new
    return df, f"{len(cols)} columns → numbers, {lost:,} unreadable values became NaN"


def convert_dtype(df, col, target):
    df = df.copy()
    s = df[col]
    if target in ("integer", "float"):
        num = pd.to_numeric(s, errors="coerce")
        if target == "integer" and not num.isna().any() and (num % 1 == 0).all():
            df[col] = num.astype("int64")
        else:
            df[col] = num.astype("float64")
    elif target == "text":
        df[col] = s.astype(object).where(s.isna(), s.astype(str))
    elif target == "category":
        df[col] = s.astype("category")
    elif target == "datetime":
        df[col] = pd.to_datetime(s, errors="coerce", format="mixed")
    elif target == "boolean":
        m = {"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False, "y": True, "n": False}
        df[col] = s.astype(str).str.strip().str.lower().map(m)
    return df, f"`{col}` → {target}"


def drop_columns(df, cols):
    return df.drop(columns=list(cols)), f"Dropped {len(cols)} columns: {', '.join(map(str, cols))}"


def drop_high_missing(df, pct):
    miss = df.isna().mean() * 100
    cols = miss[miss > pct].index.tolist()
    return df.drop(columns=cols), f"Dropped {len(cols)} columns with more than {pct:.0f}% missing: {', '.join(map(str, cols)) or '—'}"


def drop_duplicates(df, subset=None, keep="first", ignore_empty_rows=False):
    n = len(df)
    if subset and ignore_empty_rows:
        filled = df[subset].notna().mean(axis=1) >= 0.5
        out = df[~(df.duplicated(subset=subset, keep=keep) & filled)]
    else:
        out = df.drop_duplicates(subset=subset or None, keep=keep)
    where = "exact duplicates" if not subset else f"duplicates on {len(subset)} columns" + (" (rows that are mostly empty are kept)" if ignore_empty_rows else "")
    return out, f"{n - len(out):,} rows removed ({where})"


# ── missing values ───────────────────────────────────────────────────────────
NUM_STRATEGIES = ["mean", "median", "mode", "constant", "forward fill", "backward fill", "KNN (k=5)", "drop rows"]
CAT_STRATEGIES = ["mode", "constant", "forward fill", "backward fill", "drop rows"]


def impute(df, num_cols, num_strategy, cat_cols, cat_strategy, num_const=0.0, cat_const="Unknown"):
    df = df.copy()
    notes = []
    before = int(df[list(num_cols) + list(cat_cols)].isna().sum().sum()) if (num_cols or cat_cols) else 0

    if num_cols:
        if num_strategy == "drop rows":
            df = df.dropna(subset=list(num_cols))
        elif num_strategy == "KNN (k=5)":
            from sklearn.impute import KNNImputer
            from sklearn.preprocessing import StandardScaler
            idx = np.random.RandomState(42).choice(len(df), size=min(5000, len(df)), replace=False)
            ok = [c for c in num_cols if df[c].iloc[idx].notna().sum() >= 5]
            for c in num_cols:  # columns too empty for KNN fall back to the median
                if c not in ok and df[c].notna().any():
                    df[c] = df[c].fillna(df[c].median())
            if len(ok) >= 2:
                sc = StandardScaler().fit(df[ok])
                X = sc.transform(df[ok])
                knn = KNNImputer(n_neighbors=5).fit(X[idx])
                df[ok] = sc.inverse_transform(knn.transform(X))
            else:
                notes.append("KNN needs ≥ 2 numeric columns → used median")
                for c in ok:
                    df[c] = df[c].fillna(df[c].median())
        else:
            for c in num_cols:
                s = df[c]
                if s.notna().sum() == 0:
                    continue
                if num_strategy == "mean":
                    df[c] = s.fillna(s.mean())
                elif num_strategy == "median":
                    df[c] = s.fillna(s.median())
                elif num_strategy == "mode":
                    df[c] = s.fillna(s.mode().iloc[0])
                elif num_strategy == "constant":
                    df[c] = s.fillna(num_const)
                elif num_strategy == "forward fill":
                    df[c] = s.ffill()
                elif num_strategy == "backward fill":
                    df[c] = s.bfill()
    if cat_cols:
        if cat_strategy == "drop rows":
            df = df.dropna(subset=list(cat_cols))
        else:
            for c in cat_cols:
                s = df[c]
                if s.notna().sum() == 0 and cat_strategy == "mode":
                    continue
                if cat_strategy == "mode":
                    df[c] = s.fillna(s.mode().iloc[0])
                elif cat_strategy == "constant":
                    df[c] = s.fillna(cat_const)
                elif cat_strategy == "forward fill":
                    df[c] = s.ffill()
                elif cat_strategy == "backward fill":
                    df[c] = s.bfill()
    after = int(df[list(num_cols) + list(cat_cols)].isna().sum().sum()) if (num_cols or cat_cols) else 0
    detail = (f"numeric: {num_strategy} on {len(num_cols)} cols, categorical: {cat_strategy} on {len(cat_cols)} cols, "
              f"missing cells {before:,} → {after:,}" + ("".join(f", {n}" for n in notes)))
    return df, detail


# ── outliers ─────────────────────────────────────────────────────────────────
def handle_outliers(df, cols, k=1.5, action="cap"):
    df = df.copy()
    mask_any = pd.Series(False, index=df.index)
    flagged = 0
    for c in cols:
        if pd.api.types.is_bool_dtype(df[c]):
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        lo, hi = iqr_bounds(x.dropna(), k)
        m = (x < lo) | (x > hi)
        flagged += int(m.sum())
        if action == "cap":
            df[c] = x.clip(lo, hi)
        elif action == "set NaN":
            df[c] = x.mask(m)
        else:
            mask_any |= m
    if action == "remove rows":
        n = len(df)
        df = df[~mask_any]
        return df, f"IQR (k={k}), {n - len(df):,} rows removed ({flagged:,} outlier cells in {len(cols)} columns)"
    return df, f"IQR (k={k}), {flagged:,} outlier cells {'capped to the bounds' if action == 'cap' else 'set to NaN'} in {len(cols)} columns"


def apply_range(df, col, lo, hi, action="set NaN"):
    df = df.copy()
    x = pd.to_numeric(df[col], errors="coerce")
    bad = (x < lo) | (x > hi)
    if action == "remove rows":
        df = df[~bad]
    else:
        df[col] = x.mask(bad)
    return df, f"`{col}` valid range [{lo}, {hi}], {int(bad.sum()):,} values {'removed (rows)' if action == 'remove rows' else 'set to NaN'}"
