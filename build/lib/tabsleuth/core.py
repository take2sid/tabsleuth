"""
TabSleuth core: investigate a flat file (CSV) or pandas DataFrame and report what you find.

The core reads and reports. It never fills, trims or drops data on its own: every finding
lands in one report with the evidence behind it and a suggested action, and the analyst
decides. Fixes live in tabsleuth.clean; scaling for models lives in tabsleuth.prep.

Author: Siddharth Turakhia. License: MIT (see LICENSE).
"""
import re
import warnings
from itertools import combinations

import numpy as np
import pandas as pd

try:  # rich tables in Jupyter/Colab, plain print elsewhere
    from IPython.display import display as _display
except ImportError:  # pragma: no cover
    _display = print

TESTED_PANDAS = ("2.2", "3.0")
FINDING_COLUMNS = ["Area", "Item", "Finding", "Rows", "Evidence", "Suggested_action"]

# Names that imply a lower or upper limit. Whole name parts only, so 'Discount_pct' matches 'pct'.
AUTO_RULES = {
    ("unit", "qty", "quantity", "count", "sales", "price", "amount", "revenue", "cost",
     "oop", "copay", "fee", "charge", "spend", "paid"): (0, None),
    ("pct", "percent", "rate"): (0, 100),
    ("age",): (0, 120),
}
# A value that looks like a date: 2024-12-02, 12/02/2024, 1-Oct-2020, Oct 1, 2020.
DATE_LIKE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/. ]\d{1,2}[-/. ]\d{2,4}"
    r"|\d{1,2}[-/ ][A-Za-z]{3,9}[-/ ]\d{2,4}|[A-Za-z]{3,9}\.? \d{1,2},? \d{2,4})"
    r"([ T]\d{1,2}:\d{2}(:\d{2})?)?\s*$")

_CHECKS = {"count": 0}


def _tick(n=1):
    _CHECKS["count"] += int(n)


def _show(obj, show):
    if show:
        _display(obj)


def _finding(area, item, finding, rows, evidence, action):
    return dict(zip(FINDING_COLUMNS, [area, item, finding, rows, evidence, action]))


def _is_flag(s):
    return pd.api.types.is_numeric_dtype(s) and set(s.dropna().unique()) <= {0, 1}


def pandas_check(show=True):
    """Say which pandas is running and warn when it is not a tested version."""
    major_minor = ".".join(pd.__version__.split(".")[:2])
    ok = major_minor in TESTED_PANDAS
    if show:
        msg = f"pandas {pd.__version__}" + ("" if ok else
              f" (not tested; tested on {', '.join(TESTED_PANDAS)}). Results may differ.")
        print(msg)
    return ok


# ---------------------------------------------------------------- load, dictionary, dates
def load_data(source, show=False, **read_csv_kwargs):
    """Read a CSV (or copy a DataFrame) exactly as delivered. Nothing is trimmed or changed."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, **read_csv_kwargs)
    _show(df.head(), show)
    return df


def read_dictionary(source):
    """Read a data dictionary: one row per column.

    Columns used (all optional except 'column'):
      column   name in the data
      role     key, date, measure, flag, category or text
      key      y if the column is part of the unique key (the grain)
      min, max allowed limits
      signed   y if negative values are legitimate (turns off the sign check)
    """
    d = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    d.columns = d.columns.str.strip().str.lower()
    for c in ["role", "key", "min", "max", "signed"]:
        if c not in d.columns:
            d[c] = np.nan
    d["key"] = d["key"].astype(str).str.lower().str.startswith("y")
    d["signed"] = d["signed"].astype(str).str.lower().str.startswith("y")
    return d.set_index("column")


def fill_rate(df):
    """Percent filled and percent missing per column."""
    return pd.DataFrame({"Fill_Rate_%": df.notna().mean() * 100,
                         "Missing_%": df.isna().mean() * 100})


def infer_dayfirst(sample):
    """Work out day/month order from numeric dates. Returns (True/False/None, reason)."""
    parts = sample.str.extract(r"^\s*(\d{1,2})[/\-. ](\d{1,2})[/\-. ](\d{2,4})").dropna().astype(int)
    if parts.empty:
        return None, "month as text or year first: order not needed"
    first_big, second_big = (parts[0] > 12).any(), (parts[1] > 12).any()
    if first_big and not second_big:
        return True, "a first number above 12: day first"
    if second_big and not first_big:
        return False, "a second number above 12: month first"
    if first_big and second_big:
        return None, "MIXED orders in this column: check by hand"
    return None, "every date ambiguous (all numbers 12 or under): default used"


def convert_dates(df, threshold=0.90, sample_size=1000, force=None, skip=None,
                  dayfirst="auto", default_dayfirst=False, show=False):
    """Find date columns by their values, convert them, and return (data, report).

    A text column is tried only if at least `threshold` of its values LOOK like dates
    (digits with separators, or a month name), so codes such as 'T001' are never parsed.
    """
    df = df.copy()
    force, skip = force or [], skip or []
    report = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in skip:
            continue
        _tick()
        sample = df[col].dropna().astype(str).str.strip()
        sample = sample.sample(min(sample_size, len(sample)), random_state=1)
        looks = sample.str.match(DATE_LIKE).mean() if len(sample) else 0.0
        if looks < threshold and col not in force:
            report.append((col, round(looks * 100), "", "left as text (values do not look like dates)"))
            continue
        if dayfirst == "auto":
            guess, how = infer_dayfirst(sample)
            use_dayfirst = default_dayfirst if guess is None else guess
        else:
            use_dayfirst, how = (dayfirst == "day first"), "set by user"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=use_dayfirst)
        rate = parsed.notna().mean()
        if rate >= threshold or col in force:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed", dayfirst=use_dayfirst)
            report.append((col, round(rate * 100), how, "converted"))
        else:
            report.append((col, round(rate * 100), "", "left as text (under threshold)"))
    report = pd.DataFrame(report, columns=["Column", "Date_%", "Day/month order", "Action"])
    _show(report, show)
    return df, report


# ---------------------------------------------------------------- profile and text
def profile(df, high_missing=20, max_categories=20):
    """One row per column: dtype, % missing, unique count, an example, and a flag."""
    n = len(df)
    _tick(6 * df.shape[1])
    out = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(dropna=True),
        "example": df.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
    })

    def flag(row):
        if row["unique"] == 0:
            return "all blank"
        if row["unique"] == 1:
            return "constant"
        if row["unique"] == n and not row["dtype"].startswith("float"):
            return "ID-like: possible key"
        if row["missing_%"] > high_missing:
            return f"over {high_missing}% blank"
        if row["dtype"] in ("object", "string", "str") and row["unique"] <= max_categories:
            return "category"
        return ""

    out["flag"] = out.apply(flag, axis=1)
    return out


def empty_columns(df):
    """Columns that are blank in every row or hold one value in every row (not dropped)."""
    rows = []
    for c in df.columns:
        _tick()
        u = df[c].nunique(dropna=True)
        if u == 0:
            rows.append(_finding("Columns", c, "blank in every row", len(df), "0 values",
                                 "exclude from analysis"))
        elif u == 1 and df[c].notna().all():
            rows.append(_finding("Columns", c, "one value in every row", len(df),
                                 f"value: {df[c].iloc[0]}", "exclude unless other files differ"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


def text_issues(df):
    """Padded text and spelling variants that differ only by case or spacing.

    Returns (findings, proposed_mapping). The mapping sends each variant to the most
    common spelling; apply it with tabsleuth.clean.apply_mapping after review.
    """
    rows, mapping = [], {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        _tick(2)
        s = df[col].dropna().astype(str)
        padded = int((s != s.str.strip()).sum())
        if padded:
            rows.append(_finding("Text", col, "leading or trailing spaces", padded,
                                 f"e.g. '{s[s != s.str.strip()].iloc[0]}'", "trim (clean.trim_text)"))
        counts = s.value_counts()
        norm = counts.index.to_series().str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
        for _, group in counts.groupby(norm.values):
            if len(group) > 1:
                keep = group.idxmax()
                for variant, n in group.items():
                    if variant != keep and variant.strip() != keep.strip():
                        mapping.setdefault(col, {})[variant] = keep
                        rows.append(_finding("Text", col, "spelling variant", int(n),
                                             f"'{variant}' vs '{keep}' ({int(group[keep])} rows)",
                                             f"map to '{keep}' (clean.apply_mapping)"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS), mapping


def blank_report(df, threshold=10):
    """Blanks by column and the rows a drop would lose. Warns; never drops."""
    na = df.isna()
    _tick(df.shape[1])
    rows = []
    partly = [c for c in df.columns if 0 < na[c].sum() < len(df)]   # all-blank columns are reported elsewhere
    any_blank = na[partly].any(axis=1)
    lost = int(any_blank.sum())
    for c, n in na.sum().items():
        if 0 < n < len(df):
            rows.append(_finding("Blanks", c, "blank values", int(n),
                                 f"{n / len(df):.1%} of rows",
                                 "decide: unknown or zero? fill with an indicator (clean.fill_with_indicator) "
                                 "or fix at the source; dropping rows loses every other column"))
    if lost:
        pct = lost / len(df) * 100
        rows.append(_finding("Blanks", "rows", "a drop-any-blank would lose these rows", lost,
                             f"approximately {pct:.0f}% of rows",
                             "over threshold: do not drop" if pct > threshold else "prefer filling over dropping"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


def duplicate_rows(df):
    """Exact duplicate rows (every column equal). Returns (findings, index of the repeats)."""
    _tick()
    dup = df.duplicated(keep="first")
    n = int(dup.sum())
    rows = []
    if n:
        rows.append(_finding("Rows", "exact duplicates", "rows repeated in every column", n,
                             f"row numbers {list(df.index[dup][:10])}" + (" ..." if n > 10 else ""),
                             "remove if the data has a unique key (clean.drop_exact_duplicates)"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS), df.index[dup]


# ---------------------------------------------------------------- keys
def key_candidates(df, force_keep=None, force_drop=None, show=False):
    """Classify columns as possible key parts; returns the columns to EXCLUDE from find_keys."""
    force_keep, force_drop = force_keep or [], force_drop or []
    id_name = re.compile(r"(^|_)(id|code|key|no|num|npi|zip)($|_)", re.IGNORECASE)
    rows = []
    for c in df.columns:
        _tick()
        s = df[c]
        if c in force_drop:
            keep, why = False, "forced out"
        elif c in force_keep:
            keep, why = True, "forced in"
        elif not pd.api.types.is_numeric_dtype(s):
            keep, why = True, "text/date"
        elif pd.api.types.is_float_dtype(s):
            keep, why = False, "decimal = measure"
        elif id_name.search(c):
            keep, why = True, "ID-like name"
        else:
            widths = s.dropna().abs().astype("int64").astype(str).str.len()
            if len(widths) and widths.nunique() == 1 and widths.iloc[0] >= 4:
                keep, why = True, f"fixed width ({widths.iloc[0]} digits)"
            else:
                keep, why = False, "integer measure"
        rows.append({"Column": c, "Key_candidate": keep, "Reason": why})
    table = pd.DataFrame(rows)
    _show(table, show)
    return table.loc[~table.Key_candidate, "Column"].tolist()


def find_keys(df, max_cols=4, exclude=None, sample_rows=200_000, block_col=None, max_results=5):
    """Smallest column sets that identify every row. If none, explain the closest one.

    Returns (keys, explanation, blocking_rows). explanation is empty when a key exists; otherwise it names the
    column set with the fewest repeated rows and how many rows block it.
    """
    exclude = exclude or []
    n = len(df)
    cols = [c for c in df.columns if c not in exclude and df[c].notna().all()]
    card = df[cols].nunique()
    if n > sample_rows:
        if block_col:
            blocks = df[block_col].drop_duplicates().sample(frac=1, random_state=1)
            sizes = df[block_col].value_counts()
            screen = df[df[block_col].isin(blocks[sizes[blocks].cumsum().values <= sample_rows])]
        else:
            screen = df.sample(sample_rows, random_state=1)
    else:
        screen = df
    found, best = [], None
    for k in range(1, max_cols + 1):
        for combo in combinations(cols, k):
            combo = list(combo)
            _tick()
            if np.prod(card[combo].values, dtype=float) < n:
                continue
            blocking = int(screen.duplicated(subset=combo).sum())
            if blocking == 0:
                blocking = int(df.duplicated(subset=combo).sum())
            if blocking == 0:
                found.append({"Key_columns": " + ".join(combo), "Columns": k})
                if len(found) >= max_results:
                    return pd.DataFrame(found), "", 0
            elif best is None or blocking < best[1] or (blocking == best[1] and len(combo) < len(best[0])):
                best = (combo, blocking)
        if found:
            break
    why, blocking = "", 0
    if not found:
        blocking = best[1] if best else 0
        why = (f"No key with up to {max_cols} columns. Closest: {' + '.join(best[0])}, "
               f"blocked by {best[1]} repeated row(s)." if best else
               f"No key with up to {max_cols} columns among complete key candidates.")
    return pd.DataFrame(found, columns=["Key_columns", "Columns"]), why, blocking


def check_key(df, key):
    """Test a declared key (the grain): repeated keys and missing combinations."""
    rows = []
    missing = [c for c in key if c not in df.columns]
    if missing:
        return pd.DataFrame([_finding("Key", " + ".join(key), "declared key column not in data", 0,
                                      str(missing), "check the dictionary")], columns=FINDING_COLUMNS)
    _tick(2)
    reps = int(df.duplicated(subset=key).sum())
    if reps:
        rows.append(_finding("Key", " + ".join(key), "declared key repeats", reps,
                             "rows share a key value", "remove exact duplicates; investigate the rest"))
    expected = int(np.prod([df[c].nunique() for c in key], dtype=float))
    present = len(df.drop_duplicates(subset=key))
    if len(key) > 1 and present < expected:
        rows.append(_finding("Key", " + ".join(key), "combinations missing from the full grid",
                             expected - present, f"{present:,} of {expected:,} combinations present",
                             "check for missing periods or stray key values"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


# ---------------------------------------------------------------- numbers
def categorical_counts(df):
    """One combined table of Column, Value, Count, Percent for every text column."""
    out = []
    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        t = df.groupby(col, dropna=False).size().reset_index(name="Count")
        t["Percent"] = (t["Count"] / len(df) * 100).round(2)
        t = t.rename(columns={col: "Value"})
        t.insert(0, "Column", col)
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["Column", "Value", "Count", "Percent"])


def numeric_summary(df, tail_limit=0.10):
    """describe() plus unique, skew, kurtosis, % zeros, % negatives and tail flags.

    Tail flags (skipped for 0/1 columns): 'runaway max' when Q3 is under tail_limit of the
    max; 'runaway min' when the min is under the low end by the same logic (Q1 - min is more
    than (1 / tail_limit) times the IQR). Columns with Q1 = 0 are handled, not divided by.
    """
    num = df.select_dtypes(include="number")
    _tick(16 * num.shape[1])
    s = num.describe().T
    s["unique"] = num.nunique()
    s["skew"] = num.skew()
    s["kurtosis"] = num.kurt()
    s["zeros_%"] = num.eq(0).mean() * 100
    s["negatives_%"] = num.lt(0).mean() * 100

    def tails(c):
        if _is_flag(num[c]):
            return ""
        r = s.loc[c]
        flags = []
        if r["max"] > 0 and r["75%"] < tail_limit * r["max"]:
            flags.append("runaway max")
        iqr = r["75%"] - r["25%"]
        if iqr > 0 and (r["25%"] - r["min"]) > iqr / tail_limit:
            flags.append("runaway min")
        return ", ".join(flags)

    s["tail_flag"] = [tails(c) for c in s.index]
    return s.round(2)


def auto_range_rules(df, auto_rules=None):
    """Limits implied by column names (e.g. quantities and prices cannot be negative)."""
    auto_rules = auto_rules or AUTO_RULES
    rules = {}
    for col in df.select_dtypes(include="number").columns:
        tokens = [t for t in re.split(r"[^a-z]+", col.lower()) if t]
        for keys, limits in auto_rules.items():
            if any(t.startswith(k) for t in tokens for k in keys):
                rules[col] = limits
                break
    return rules


def range_check(df, rules):
    """Count values outside allowed limits; rules = {column: (low, high)}, None = no limit."""
    rows = []
    for col, (lo, hi) in rules.items():
        if col not in df.columns:
            continue
        _tick()
        s = df[col]
        below = int((s < lo).sum()) if lo is not None and not pd.isna(lo) else 0
        above = int((s > hi).sum()) if hi is not None and not pd.isna(hi) else 0
        if below or above:
            rows.append(_finding("Range", col, "outside allowed limits", below + above,
                                 f"{below} below {lo}, {above} above {hi}", "check the source; fix or exclude"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


def sign_check(df, share=0.99, skip=None):
    """Negatives in a column that is otherwise non-negative are probably errors.

    Flags a column when at least `share` of its values are zero or positive but some are
    negative. skip = columns where negatives are legitimate (net change, margin, returns).
    """
    rows = []
    for col in df.select_dtypes(include="number").columns:
        if col in (skip or []):
            continue
        _tick()
        s = df[col].dropna()
        neg = int((s < 0).sum())
        if neg and len(s) and (s >= 0).mean() >= share:
            rows.append(_finding("Sign", col, "rare negatives in a non-negative column", neg,
                                 f"{(s >= 0).mean():.1%} of values are zero or positive; min {s.min()}",
                                 "probably reversals or errors: check the source"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


def date_check(df, as_of=None, actuals_only=False, earliest="1900-01-01", share=0.01):
    """Dates that stand apart from the bulk, plus facts about the as-of date.

    For each date column: find its rhythm (most common gap between distinct dates), find the
    main run of dates, and flag dates that sit beyond a gap from that run when they are a
    small share of rows (at most `share`). Dates after `as_of` are reported as a fact; they
    are flagged only when actuals_only=True, so forecast files are not punished.
    """
    rows = []
    earliest = pd.Timestamp(earliest)
    for col in df.select_dtypes(include="datetime").columns:
        _tick(3)
        s = df[col].dropna()
        if s.empty:
            continue
        before = int((s < earliest).sum())
        if before:
            rows.append(_finding("Dates", col, f"before {earliest.date()}", before,
                                 f"min {s.min().date()}", "check the source"))
        u = pd.Series(np.sort(s.unique()))
        if len(u) > 3:
            gaps = u.diff().dropna()
            rhythm = gaps.mode().iloc[0]
            breaks = list(gaps.index[gaps > 2 * rhythm])
            edges = [0] + breaks + [len(u)]
            runs = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
            main = max(runs, key=lambda r: s.isin(u.iloc[r[0]:r[1]]).sum())
            outside = u[~u.index.isin(range(*main))]
            n_out = int(s.isin(outside).sum())
            if n_out and n_out / len(s) <= share:
                rows.append(_finding("Dates", col, "dates apart from the main run", n_out,
                                     f"rhythm {rhythm.days} day(s); main run {u.iloc[main[0]].date()} to "
                                     f"{u.iloc[main[1] - 1].date()}; outside: "
                                     + ", ".join(str(d.date()) for d in outside[:5]),
                                     "check the source: typo, test or misplaced rows"))
        if as_of is not None:
            after = int((s > pd.Timestamp(as_of)).sum())
            if after:
                rows.append(_finding("Dates", col, f"after the as-of date {pd.Timestamp(as_of).date()}", after,
                                     "flagged: file declared actuals only" if actuals_only
                                     else "reported as a fact; fine for forecast or scheduled data",
                                     "check the source" if actuals_only else "no action unless actuals only"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


def iqr_outliers(df, k=1.5, zero_heavy=0.5):
    """Tukey fences per numeric column, ranked by how far the most extreme value sits.

    0/1 columns are skipped. For zero-heavy columns (at least `zero_heavy` zeros, such as
    pulsed campaigns) fences use the non-zero values only, so 'on' weeks are not outliers.
    """
    rows = []
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if s.empty or _is_flag(s):
            continue
        _tick()
        basis = "all values"
        if (s == 0).mean() >= zero_heavy and (s != 0).sum() > 3:
            s, basis = s[s != 0], "non-zero values (zero-heavy column)"
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        n_low, n_high = int((s < low).sum()), int((s > high).sum())
        far = max((q1 - s.min()) / iqr if iqr else 0, (s.max() - q3) / iqr if iqr else 0)
        rows.append({"Column": col, "Basis": basis, "Lower_fence": round(low, 2), "Upper_fence": round(high, 2),
                     "Below": n_low, "Above": n_high,
                     "Outlier_%": round((n_low + n_high) / len(s) * 100, 2),
                     "Most_extreme_x_IQR": round(far, 1)})
    out = pd.DataFrame(rows)
    return out.sort_values("Most_extreme_x_IQR", ascending=False).set_index("Column") if len(out) else out


def extreme_values(df, outliers, date_col=None, far=10.0, cluster_share=0.25):
    """Values more than `far` IQRs past the fence, tagged isolated or clustered.

    Clustered: in the same period at least `cluster_share` of rows are also outliers in that
    column (a campaign burst). Isolated: alone in its period (more likely a data error).
    """
    rows = []
    for col in outliers.index if len(outliers) else []:
        o = outliers.loc[col]
        s = df[col]
        iqr = (o.Upper_fence - o.Lower_fence) / (1 + 2 * 1.5) if o.Upper_fence > o.Lower_fence else 0
        if not iqr:
            continue
        hit = (s > o.Upper_fence + far * iqr) | (s < o.Lower_fence - far * iqr)
        if not hit.any():
            continue
        _tick()
        tags = "isolated"
        if date_col is not None:
            base = s[s != 0] if str(o.Basis).startswith("non-zero") else s
            out_mask = ((base > o.Upper_fence) | (base < o.Lower_fence)).reindex(s.index, fill_value=False)
            per_period = out_mask.groupby(df[date_col]).mean()
            shares = df.loc[hit, date_col].map(per_period)
            n_iso = int((shares < cluster_share).sum())
            tags = f"{n_iso} isolated, {int(hit.sum()) - n_iso} clustered"
        rows.append(_finding("Outliers", col, f"values over {far:g} IQRs past the fence", int(hit.sum()),
                             f"max {s.max():,.0f} vs upper fence {o.Upper_fence:,.0f}; {tags}",
                             "isolated extremes: check units or entry errors; clustered: likely real bursts"))
    return pd.DataFrame(rows, columns=FINDING_COLUMNS)


# ---------------------------------------------------------------- one call
def run_investigation(source, dictionary=None, key=None, as_of=None, actuals_only=False,
                      range_rules=None, blank_threshold=10, show=True):
    """Investigate a flat file (CSV path) or DataFrame. Returns a dict of results.

    results["findings"] is the one report: every finding with evidence and a suggested action.
    Nothing is filled, trimmed or dropped, except exact duplicate rows when a unique key is
    declared (by `key` or the dictionary); those removals are listed in the findings.
    """
    _CHECKS["count"] = 0
    pandas_ok = pandas_check(show=show)
    raw = load_data(source)
    d = read_dictionary(dictionary) if dictionary is not None else None
    if key is None and d is not None and d["key"].any():
        key = d.index[d["key"]].tolist()
    signed = d.index[d["signed"]].tolist() if d is not None else []
    rules = auto_range_rules(raw)
    if d is not None:
        for c, r in d.iterrows():
            if c in raw.columns and (pd.notna(r["min"]) or pd.notna(r["max"])):
                rules[c] = (r["min"] if pd.notna(r["min"]) else None, r["max"] if pd.notna(r["max"]) else None)
    rules.update(range_rules or {})

    typed, dates = convert_dates(raw)
    findings = [empty_columns(typed)]
    text, mapping = text_issues(typed)
    findings += [text, blank_report(typed, blank_threshold)]
    dups, dup_index = duplicate_rows(typed)
    data = typed
    if len(dup_index) and key:
        data = typed.drop(index=dup_index)
        dups["Finding"] = "rows repeated in every column: REMOVED (unique key declared)"
        dups["Suggested_action"] = "removed rows listed in Evidence"
    findings.append(dups)

    not_keys = key_candidates(data)
    if key:
        findings.append(check_key(data, key))
        keys = pd.DataFrame({"Key_columns": [" + ".join(key)], "Columns": [len(key)]})
    else:
        keys, why, blocking = find_keys(data, exclude=not_keys)
        if why:
            findings.append(pd.DataFrame([_finding("Key", "unique key", why, blocking, "",
                                                   "remove exact duplicates, or declare the key")],
                                         columns=FINDING_COLUMNS))
    summary = numeric_summary(data)
    for c in summary.index[summary["tail_flag"] != ""]:
        far_rows = int((data[c] > 10 * summary.loc[c, "75%"]).sum()) if "max" in summary.loc[c, "tail_flag"] else 0
        findings.append(pd.DataFrame([_finding("Tails", c, summary.loc[c, "tail_flag"], far_rows,
                                               f"max {summary.loc[c, 'max']:,} vs Q3 {summary.loc[c, '75%']:,}",
                                               "see extreme values")], columns=FINDING_COLUMNS))
    findings += [range_check(data, rules), sign_check(data, skip=signed + list(rules)),
                 date_check(data, as_of=as_of, actuals_only=actuals_only)]
    outliers = iqr_outliers(data)
    date_cols = list(data.select_dtypes(include="datetime").columns)
    findings.append(extreme_values(data, outliers, date_col=date_cols[0] if date_cols else None))
    report = pd.concat([f for f in findings if len(f)], ignore_index=True) if any(len(f) for f in findings) \
        else pd.DataFrame(columns=FINDING_COLUMNS)
    checks = _CHECKS["count"]
    if show:
        print(f"{len(raw):,} rows x {raw.shape[1]} columns · {checks:,} checks run · "
              f"{len(report)} finding(s)")
        _display(report if len(report) else "No findings.")
    return {"data": data, "dates": dates, "profile": profile(typed), "findings": report,
            "keys": keys, "categories": categorical_counts(data), "numeric_summary": summary,
            "outliers": outliers, "text_mapping": mapping, "checks_run": checks,
            "pandas_tested": pandas_ok}
