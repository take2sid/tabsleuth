"""
TabSleuth clean: apply the fixes the investigation proposed, one decision at a time.

Every function returns (data, report): the changed copy and a table of what changed, so
nothing is altered without a record. The original data is never modified in place.

Author: Siddharth Turakhia. License: MIT (see LICENSE).
"""
import pandas as pd

CHANGE_COLUMNS = ["Step", "Column", "Change", "Rows"]


def _report(rows):
    return pd.DataFrame(rows, columns=CHANGE_COLUMNS)


def trim_text(df, columns=None):
    """Remove leading and trailing spaces from text values and column names."""
    out = df.copy()
    rows = []
    renamed = {c: c.strip() for c in out.columns if isinstance(c, str) and c != c.strip()}
    if renamed:
        out = out.rename(columns=renamed)
        rows.append(("trim", "column names", f"trimmed {len(renamed)} name(s)", 0))
    for col in columns or out.select_dtypes(include=["object", "string"]).columns:
        s = out[col]
        mask = s.notna() & (s.astype(str) != s.astype(str).str.strip())
        if mask.any():
            out.loc[mask, col] = s[mask].astype(str).str.strip()
            rows.append(("trim", col, "leading or trailing spaces removed", int(mask.sum())))
    return out, _report(rows)


def apply_mapping(df, mapping):
    """Replace spelling variants: mapping = {column: {variant: preferred}}.

    Use the mapping proposed by tabsleuth.core.text_issues after reviewing it.
    """
    out = df.copy()
    rows = []
    for col, pairs in mapping.items():
        for old, new in pairs.items():
            mask = out[col] == old
            if mask.any():
                out.loc[mask, col] = new
                rows.append(("map", col, f"'{old}' -> '{new}'", int(mask.sum())))
    return out, _report(rows)


def drop_exact_duplicates(df):
    """Remove rows repeated in every column, keeping the first; the report lists the rows."""
    dup = df.duplicated(keep="first")
    rows = [("dedupe", "all columns", f"removed rows {list(df.index[dup])}", int(dup.sum()))] if dup.any() else []
    return df.loc[~dup].copy(), _report(rows)


def fill_with_indicator(df, column, method="neighbors", value=None, by=None, order=None):
    """Fill blanks in one column and add <column>_imputed (1 = filled) so models can tell.

    method: 'neighbors' (mean of the previous and next value within each `by` group, sorted
    by `order`), 'median' (median within each `by` group), or 'value' (a constant, e.g. 0 when
    the source confirms blank means none).
    """
    out = df.copy()
    blank = out[column].isna()
    out[column + "_imputed"] = blank.astype(int)
    if not blank.any():
        return out, _report([])
    if method == "value":
        out.loc[blank, column] = value
    elif method == "median":
        med = out.groupby(by)[column].transform("median") if by else out[column].median()
        out.loc[blank, column] = med[blank] if by else med
    else:
        work = out.sort_values(order) if order else out
        grouped = work.groupby(by)[column] if by else work[column]
        prev_, next_ = grouped.ffill(), grouped.bfill()
        filled = pd.concat([prev_, next_], axis=1).mean(axis=1)
        out.loc[blank, column] = filled.reindex(out.index)[blank]
    return out, _report([("fill", column, f"filled by {method}; flag in {column}_imputed", int(blank.sum()))])
