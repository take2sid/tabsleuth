"""TabSleuth: investigate a flat file or DataFrame, report every finding with its evidence,
and leave the decisions to the analyst.

    import tabsleuth as ts
    results = ts.run_investigation("your_file.csv")
    results["findings"]          # one report: what was found, evidence, suggested action

Modules: tabsleuth.core (investigate), tabsleuth.clean (apply fixes, with a record),
tabsleuth.prep (scaling for models).
"""
from . import clean, prep
from .core import *  # noqa: F401,F403
from .core import run_investigation, read_dictionary, TESTED_PANDAS

__version__ = "2.0.0"
