# TabSleuth

**v2.0 · Python · pandas · scikit-learn · MIT license · Author: Siddharth Turakhia**

## In plain words

You hand it a **flat file (CSV) or a pandas DataFrame**. It reports what is in each column, what looks wrong (blanks, impossible values, stray dates, duplicates, spelling variants, extreme values), and the **evidence behind each finding with a suggested action**. The core does not fill, trim or drop data on its own: **it proposes with evidence, and the analyst decides.** Fixes are applied separately, each with a record of what changed.

## What it found on a test file (measured)

A simulated weekly pharma promotion panel (40 territories × 104 weeks, 4,165 rows, 16 columns) was seeded with **9 known problems**: blank values, negative counts, stray future weeks, padded codes, a spelling variant, a unit error (values 1,000 times too large), duplicate rows, an empty column and a constant column.

| | Found | Partly found | Missed |
|---|---|---|---|
| v1.1 (previous release) | 4 | 2 | 3 |
| **v2.0** | **9** | 0 | 0 |

- Same results on pandas 2.2 and 3.0.
- **About 290 checks** run on that file in under a second; each run reports its own check count.
- With v1.1, a run plus review of its reports took **about 3 minutes** for a reviewer who knew the file; a first review of an unfamiliar file takes longer.
- An analyst reading the v1.1 reports step by step found 8 of the 9 problems, which is the case for keeping the analyst in the loop.

## Quick start

```python
# In Colab or any notebook:  !pip install git+https://github.com/take2sid/data-investigation-toolkit
import tabsleuth as ts

results = ts.run_investigation("your_file.csv", as_of="2026-11-26")
results["findings"]     # one report: Area, Item, Finding, Rows, Evidence, Suggested_action
results["profile"]      # one row per column: type, % missing, unique, example, flag
results["keys"]         # the smallest set of columns that identifies every row
results["checks_run"]   # how many checks this run performed
```

Other results: `data`, `dates`, `categories`, `numeric_summary`, `outliers`, `text_mapping` (proposed spelling fixes), `pandas_tested`.

## Where it fits

Data moves through three layers (often called bronze, silver and gold):

| Layer | Meaning | TabSleuth |
|---|---|---|
| **Landed** | as delivered | `core` reads it without changing it |
| **Trusted** | validated, documented, still in business units (dollars, scripts, calls) | `core` reports; `clean` applies the fixes you approve |
| **Model-ready** | scaled, features built for a model | `prep` adds scaled columns beside the originals |

## Modules

**`tabsleuth.core`: investigate and report**

| Step | Function | What it tells you |
|---|---|---|
| 1 Load | `load_data` | Reads the file exactly as delivered. |
| 2 Dates | `convert_dates` | Tries a text column only if its values look like dates, so codes such as T001 stay text; infers day/month order. |
| 3 Profile | `profile`, `empty_columns` | Type, % missing, unique count and a flag per column; columns that are empty or hold one value. |
| 4 Text | `text_issues` | Padded values, and spellings that differ only by case or spacing, with a proposed mapping to the most common spelling. |
| 5 Blanks | `blank_report` | Blanks by column and how many rows a drop would lose. Warns; does not drop. |
| 6 Duplicates | `duplicate_rows` | Rows repeated in every column. |
| 7 Keys | `find_keys`, `check_key` | The smallest unique key; if none, the closest key and the rows blocking it. A declared key is tested for repeats and gaps in the grid. |
| 8 Numbers | `numeric_summary` | describe() plus skew, % zeros, % negatives and tail flags ("runaway max" when the 75th percentile is under 10% of the max). |
| 9 Limits | `range_check`, `sign_check` | Limits from column names or your dictionary; rare negatives in a column that is otherwise non-negative. |
| 10 Dates | `date_check` | Dates that stand apart from the main run (found from the data's own rhythm); dates after the as-of date are reported as a fact. |
| 11 Outliers | `iqr_outliers`, `extreme_values` | Interquartile range (IQR) fences, ranked by distance; 0/1 columns skipped; zero-heavy columns judged on their non-zero values; extremes tagged isolated (likely errors) or clustered (likely real bursts). |

**`tabsleuth.clean`: apply approved fixes.** Each returns the changed copy and a table of what changed: `trim_text`, `apply_mapping`, `drop_exact_duplicates`, `fill_with_indicator` (fills blanks and adds a 0/1 column marking filled rows, so a model can tell them apart).

**`tabsleuth.prep`: scaling for models.** `choose_scaler` picks Standard, MinMax, Robust or log-then-MinMax from each column's shape, with the reason; `scale_columns` adds the scaled columns and keeps the originals.

## Using a data dictionary

Pass a CSV with one row per column; every field except `column` is optional:

| column | role | key | min | max | signed |
|---|---|---|---|---|---|
| week_start | date | y | | | |
| territory | key | y | | | |
| net_change | measure | | | | y |

```python
results = ts.run_investigation("panel.csv", dictionary="dictionary.csv", as_of="2026-11-26")
```

- `key = y` declares the grain. TabSleuth then tests that key, and removes rows repeated in every column, listing each removal in the findings.
- `min` and `max` set limits; `signed = y` marks columns where negative values are legitimate.
- Without a dictionary, TabSleuth infers what it can from the values and column names.

## Assumptions

- The data fits in memory; pandas 2.0 or later. Tested on pandas 2.2 and 3.0; each run prints the version and warns on others.
- Blanks are the form of missing it recognizes. Codes such as -999 or "unknown" pass as values unless a dictionary limit catches them.
- Limits inferred from column names expect English words (cost, price, pct). A dictionary removes this dependence.
- A text column is treated as dates when at least 90% of its values look like dates and parse as dates.
- Outlier fences assume roughly one-humped data; zero-heavy columns are judged on their non-zero values.
- A key search stops at four columns; declare longer keys in the dictionary.

## Design choices

- **Propose with evidence; the analyst decides.** Every finding carries its evidence and a suggested action.
- **Nothing changes without a record.** The core reads; `clean` changes only what you ask, and reports it.
- **Rare exceptions are the suspects.** A few negatives in a column that is otherwise non-negative, or a few dates apart from the main run, are flagged; a forecast file with many future dates is not.
- **One report.** Findings from every step land in one table, not scattered across outputs.
- **Business units stay.** Scaled columns sit beside the originals.

## What is coming

Modules in development, shared as they are ready (no dates):

1. **Regression readiness:** screening before a model is fit (collinearity, linearity, influential points) and diagnostics after (residual checks).
2. **Visualization:** a chart for each finding, such as box plots for each measure.
3. **Feature engineering:** candidates proposed from the data with the evidence behind them: combining closely related features, indicator variables for breaks, and interactions.

## Updates

Updated when a real or simulated dataset exposes a gap; no fixed schedule. Each release names the kind of data that prompted it. Three kinds: **Fix** (a defect; 2.0.x), **Gap** (a new check a dataset showed was missing; 2.1), **Docs** (wording only).

- **2.0** Renamed TabSleuth; one findings report; text, duplicate, sign, date-rhythm and extreme-value checks; data dictionary; no automatic drops; scaling moved to `prep`; fixes moved to `clean`. Prompted by a simulated pharma marketing-mix panel.
- **1.1** Skipped-items report, date check, money words in the negative-value rule.
- **1.0** First release.

**Moving from 1.1:** `data_investigation.py` stays in this repository with its 1.1 behavior, so existing `import data_investigation` code keeps working. New work should use `import tabsleuth`.

## How AI was used

Siddharth Turakhia designed the checks, the decision rules and the tests, and reviewed every finding on the test file. The code was drafted with AI assistance (Claude, Anthropic); he reviewed and tested each function before release.

Free to use and adapt under the MIT license, with credit to the author. Contact: [linkedin.com/in/sidturakhia](https://www.linkedin.com/in/sidturakhia)
