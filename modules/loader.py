"""Reading CSV / Excel files (with friendly errors)."""
import io

import pandas as pd

EXCEL_EXT = (".xlsx", ".xlsm", ".xls")
CSV_EXT = (".csv", ".txt", ".tsv")


def _unique(names: list) -> list:
    """Give repeated column names a numeric suffix."""
    out = []
    for name in names:
        new, i = name, 2
        while new in out:
            new, i = f"{name}_{i}", i + 1
        out.append(new)
    return out


def sheet_names(data: bytes, name: str) -> list:
    if name.lower().endswith(EXCEL_EXT):
        return pd.ExcelFile(io.BytesIO(data)).sheet_names
    return []


def read(data: bytes, name: str, sheet=None) -> pd.DataFrame:
    n = name.lower()
    if n.endswith(EXCEL_EXT):
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0)
    elif n.endswith(CSV_EXT):
        df, last = None, None
        for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(data), encoding=enc, low_memory=False)
                head = data[:2000].decode(enc, errors="ignore").splitlines()[:1]
                if df.shape[1] == 1 and head and any(sep in head[0] for sep in (";", "\t", "|")):  # another separator
                    df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
                break
            except UnicodeDecodeError as e:
                last = e
        if df is None:
            raise ValueError(f"Could not decode the file: {last}")
    else:
        raise ValueError("Unsupported file type. Please upload a CSV or Excel file (.csv, .xlsx, .xls).")
    if df.empty:
        raise ValueError("The file has no rows.")
    df.columns = _unique([str(c).strip() for c in df.columns])
    return df
