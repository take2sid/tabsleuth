"""
TabSleuth prep: get trusted data ready for models (the Model-ready layer).

Scaling changes units, so scaled columns are added beside the originals and the business
units are kept. Each scaler is chosen from the column's shape, with the reason.

Author: Siddharth Turakhia. License: MIT (see LICENSE).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .core import _is_flag, iqr_outliers, numeric_summary


def choose_scaler(df, outlier_limit=1.0, skew_limit=1.0, exclude=None):
    """Pick a scaler per numeric column from its distribution, with the reason.
    exclude = columns never to scale (e.g. numeric IDs)."""
    exclude = exclude or []
    summary, outliers = numeric_summary(df), iqr_outliers(df)
    rows = []
    for col in [c for c in summary.index if c not in exclude]:
        sk, mn = summary.loc[col, "skew"], summary.loc[col, "min"]
        out_pct = outliers.loc[col, "Outlier_%"] if col in outliers.index else 0.0
        if _is_flag(df[col]):
            pick, why = "None", "0/1 flag: scaling adds nothing"
        elif out_pct > outlier_limit:
            pick, why = "RobustScaler", f"{out_pct}% outliers would distort MinMax and Standard"
        elif abs(sk) > skew_limit and mn >= 0:
            pick, why = "log1p, then MinMaxScaler", f"skew {sk}: log pulls in the long tail first"
        elif abs(sk) <= 0.5:
            pick, why = "StandardScaler", f"skew {sk}: close to symmetric, z-scores read cleanly"
        else:
            pick, why = "MinMaxScaler", f"skew {sk}, no outlier problem: safe to squeeze into 0-1"
        rows.append({"Column": col, "Scaler": pick, "Why": why})
    return pd.DataFrame(rows).set_index("Column")


def scale_columns(df, scaler_choice, always_minmax=True):
    """Add <col>_minmax (optional) plus the chosen scaled column; originals are kept."""
    cols = [c for c in scaler_choice.index if scaler_choice.loc[c, "Scaler"] != "None"]
    out = df.copy()
    if always_minmax and cols:
        out[[c + "_minmax" for c in cols]] = MinMaxScaler().fit_transform(df[cols])
    for c in cols:
        pick = scaler_choice.loc[c, "Scaler"]
        if pick == "StandardScaler":
            out[c + "_standard"] = StandardScaler().fit_transform(df[[c]]).ravel()
        elif pick == "RobustScaler":
            out[c + "_robust"] = RobustScaler().fit_transform(df[[c]]).ravel()
        elif pick == "log1p, then MinMaxScaler":
            out[c + "_log_minmax"] = MinMaxScaler().fit_transform(np.log1p(df[[c]])).ravel()
    return out
