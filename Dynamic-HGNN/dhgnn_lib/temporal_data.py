"""Loader for the cell tracks in ``ce_temporal_data.csv``.

The file holds 14 EPIC embryos one after another, without an embryo column, so
the same cell name shows up several times per timepoint. The embryos were
recorded separately (own position offset, own developmental timing), so their
rows must not be combined into one frame.
"""

from __future__ import annotations

import os

import pandas as pd

# The first embryo in the file is the only one tracked over all 190 timepoints.
DEFAULT_EMBRYO = 0


def add_embryo_ids(ctd: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``ctd`` with an ``embryo`` column (0, 1, 2, ...).

    Within one embryo all rows of a cell are consecutive, and a mother is listed
    before her daughters. A cell that comes back after its track has ended, or
    that comes after one of its daughters, therefore starts the next embryo. The
    second case is needed because most recordings start after AB has divided.
    """
    embryo = 0
    seen: set = set()     # cells of this embryo so far
    mothers: set = set()  # their mothers
    current = None
    ids = []
    for cell, mother in zip(ctd["cell"], ctd["mother"]):
        if cell != current:
            if cell in seen or cell in mothers:
                embryo += 1
                seen, mothers = set(), set()
            seen.add(cell)
            mothers.add(mother)
            current = cell
        ids.append(embryo)
    return ctd.assign(embryo=ids)


def load_temporal_data(raw_dir: str, embryo: int = DEFAULT_EMBRYO) -> pd.DataFrame:
    """Load the cell tracks of a single embryo."""
    ctd = add_embryo_ids(pd.read_csv(os.path.join(raw_dir, "ce_temporal_data.csv")))
    out = ctd[ctd["embryo"] == embryo].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"embryo {embryo} not found, the file has embryos 0..{ctd['embryo'].max()}")
    return out
