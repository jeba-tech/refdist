"""
Rebuild every population in memory from the cached candidates and check that it
picks exactly the documents in the frozen population files. Writes nothing.

Needs the candidate cache (data/interim/candidates/, made by the first build) and
the frozen populations (data/processed/strata/). For a pair's second member (S4,
S5) the frozen partner supplies the counts, as in the original build.

Usage:  python scripts/check_rebuild.py            # all twelve populations
        python scripts/check_rebuild.py S6 S12     # some of them
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from refdist import config  # noqa: E402
from refdist.corpora import build  # noqa: E402


def check(stratum: str) -> bool:
    frozen = pd.read_parquet(build.stratum_file(stratum)).reset_index(drop=True)
    df, log = build.select_stratum(stratum)
    if df is None:
        print(f"{stratum:4}  {log['status']}")
        return False
    df = df.reset_index(drop=True)
    n_same = len(set(df["doc_id"]) & set(frozen["doc_id"]))
    rows_equal = list(df.columns) == list(frozen.columns) and df.equals(frozen)
    ok = n_same == len(frozen) == len(df) and rows_equal
    print(f"{stratum:4}  {n_same:5d} / {len(frozen)} documents match, rows identical: {rows_equal}  "
          f"(fill rule: {build.FILL_RULE.get(stratum, 'nearest')})  {'OK' if ok else 'DIFFERENT'}", flush=True)
    return ok


def main(argv: list[str]) -> int:
    strata = argv or list(config.STRATA)
    bad = [s for s in strata if not check(s)]
    print("\nAll populations rebuild exactly." if not bad else f"\nDifferent: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
