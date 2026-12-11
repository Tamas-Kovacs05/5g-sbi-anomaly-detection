"""
A teljes munkamenet-elemzes lefuttatasa a spec 10. pontja szerinti sorrendben.

Minden fazis kimenete kulon szoveges riportba kerul a reports/08_sessions
konyvtarba, az abrak a reports/08_sessions/figures ala.

Sorrend (spec 10.):
    0. fazis  feasibility      -- eldonti, hogy az irany jarhato-e
    1. fazis  structure        -- leiro, alacsony kockazat
    5. fazis  conflict_409     -- kis munka, potencialisan eros eredmeny
    4. fazis  aggregation      -- kozvetlenul javitja a detektort
    6. fazis  relative_threshold -- a fo kutatasi kerdeshez kot vissza
    2. fazis  degradation
    3. fazis  predictive
    7. fazis  evaluation       -- kozos kiertekelesi keret

Hasznalat:
    python src/08_sessions/run_all.py
    python src/08_sessions/run_all.py --skip-build      # meglevo parquet-bol
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from _common import REPORT_DIR, ensure_dirs

HERE = Path(__file__).resolve().parent

# (script, riportfajl, extra kapcsolok)
STEPS = [
    ("session_builder.py", "00_session_builder.txt", ["--sensitivity"]),
    ("feasibility.py", "01_feasibility.txt", []),
    ("structure.py", "02_structure.txt", []),
    ("conflict_409.py", "03_conflict_409.txt", []),
    ("aggregation.py", "04_aggregation.txt", ["--iterations", "2000"]),
    ("relative_threshold.py", "05_relative_threshold.txt", []),
    ("degradation.py", "06_degradation.txt", ["--mixed"]),
    ("predictive.py", "07_predictive.txt", []),
    ("evaluation.py", "08_evaluation.txt", ["--repeats", "3"]),
]


def run(script: str, report: str, extra: list[str]) -> bool:
    path = HERE / script
    out_path = REPORT_DIR / report
    print(f"  {script:<24s} -> {out_path.name} ", end="", flush=True)
    started = time.time()
    proc = subprocess.run([sys.executable, str(path), *extra],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    out_path.write_text(proc.stdout + ("\n" + proc.stderr if proc.returncode else ""),
                        encoding="utf-8")
    ok = proc.returncode == 0
    print(f"[{'OK' if ok else 'HIBA'}]  {time.time() - started:.1f}s")
    if not ok:
        print(proc.stderr[-2000:])
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-build", action="store_true",
                    help="a session_features ujraepitesenek kihagyasa")
    args = ap.parse_args()

    ensure_dirs()
    print("MUNKAMENET-SZINTU RTT-ELEMZES -- teljes futas\n")

    if not args.skip_build:
        if not run("session_features.py", "_build.txt", []):
            sys.exit("A tablak epitese elszallt, a fazisok nem futtathatok.")

    failed = [s for s, r, e in STEPS if not run(s, r, e)]
    print(f"\nRiportok: {REPORT_DIR}")
    if failed:
        sys.exit(f"Sikertelen: {', '.join(failed)}")
    print("Minden fazis lefutott.")


if __name__ == "__main__":
    main()
