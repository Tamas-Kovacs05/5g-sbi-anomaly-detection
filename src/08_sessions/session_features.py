"""
Szarmaztatott munkamenet-mezok (spec 1.1) es a ket kimeneti tabla eloallitasa.

Tranzakcio szinten:
    session_key, seq_in_session, seq_reverse, t_since_session_start,
    t_since_prev_in_session, session_length, session_duration_s,
    is_first, is_last, session_complete, session_gap_affected

Munkamenet szinten (egy sor = egy munkamenet): hossz, idotartam, muvelet-
osszetetel, eletciklus-jelolok, RTT-osszefoglalok, create RTT, anomalia-szam.

Kimenet:
    data/processed/sbi_full_with_session.parquet   (tranzakcio szint)
    data/processed/sessions.parquet                (munkamenet szint)

Hasznalat:
    python src/08_sessions/session_features.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import (DEFAULT_PARQUET, SESSIONS_PARQUET, TRANSACTIONS_PARQUET,
                     add_group_iqr_flags, ensure_dirs, header,
                     pod_to_replicaset, sub)
from session_builder import build_all

# a create-tol szamitva ez a muveletsor a "szabalyos" eletciklus
LIFECYCLE_OPS = ["create", "assign_ebi", "n1n2", "modify", "retrieve",
                 "release", "notify", "unknown"]

# a munkamenet elso ennyi ezredmasodperce szamit felepitesi fazisnak
SETUP_WINDOW_MS = 30_000


def add_transaction_features(built: pd.DataFrame) -> pd.DataFrame:
    """Spec 1.1: munkamenet-kontextus minden tranzakciora."""
    tx = built.sort_values("start_time").copy()
    tx["replicaset"] = tx["req_pod"].map(pod_to_replicaset)

    keyed = tx["session_key"].notna()
    g = tx[keyed].groupby("session_key", observed=True)

    tx.loc[keyed, "seq_in_session"] = g.cumcount() + 1
    tx.loc[keyed, "session_length"] = g["start_time"].transform("size")
    tx["seq_reverse"] = tx["session_length"] - tx["seq_in_session"] + 1

    t0 = g["start_time"].transform("first")
    t1 = g["start_time"].transform("last")
    tx.loc[keyed, "t_since_session_start"] = (
        tx.loc[keyed, "start_time"] - t0).dt.total_seconds() * 1000
    tx.loc[keyed, "session_duration_s"] = (t1 - t0).dt.total_seconds()
    tx.loc[keyed, "t_since_prev_in_session"] = (
        g["start_time"].diff().dt.total_seconds() * 1000)

    tx["is_first"] = tx["seq_in_session"] == 1
    tx["is_last"] = tx["seq_reverse"] == 1

    # eletciklus: create a munkamenet elejen, release-jelolo barhol
    tx.loc[keyed, "has_create"] = g["is_create_ok"].transform("max").astype(bool)
    tx.loc[keyed, "has_release"] = g["is_release_marker"].transform("max").astype(bool)
    tx["session_complete"] = (tx["has_create"] == True) & (tx["has_release"] == True)  # noqa: E712
    tx["session_gap_affected"] = tx["session_gap_affected"] == True  # noqa: E712

    tx["session_phase"] = _session_phase(tx, keyed, g)
    return tx


def _session_phase(tx: pd.DataFrame, keyed: pd.Series, g) -> pd.Series:
    """Munkamenet-fazis: setup / steady / teardown.

    A 4. fazis diagnosztikaja szerint az RTT-t a muvelettipusnal erosebben
    hatarozza meg, hogy a tranzakcio a PDU munkamenet felepitesehez, allando
    allapotahoz vagy lebontasahoz tartozik-e: ugyanaz a `modify` a felepiteskor
    ~100 ms, a lebontaskor ~1-3 ms. A fazis munkamenet-hossztol fuggetlen,
    ezert az orias munkamenetekre is ertelmes -- a puszta sorszammal ellentetben.
    """
    phase = pd.Series("steady", index=tx.index, dtype="object")
    setup = keyed & tx["has_create"].fillna(False).astype(bool) & \
        (tx["t_since_session_start"] <= SETUP_WINDOW_MS)
    # a lezarasi jelolotol (NAS release) a munkamenet vegeig
    released = g["is_release_marker"].cumsum() > 0
    teardown = keyed & released.reindex(tx.index).fillna(False).astype(bool)
    phase = phase.mask(setup, "setup").mask(teardown, "teardown")
    phase = phase.mask(~keyed, None)
    return phase


def build_session_table(tx: pd.DataFrame) -> pd.DataFrame:
    """Egy sor = egy munkamenet."""
    s = tx[tx["session_key"].notna()].copy()
    g = s.groupby("session_key", observed=True)

    sess = pd.DataFrame({
        "imsi_hash": g["imsi_hash"].first(),
        "psi": g["psi"].first(),
        "session_instance_id": g["session_instance_id"].first(),
        "start_time": g["start_time"].min(),
        "end_time": g["end_time"].max(),
        "session_length": g.size(),
        "session_duration_s": g["session_duration_s"].first(),
        "session_open_reason": g["session_open_reason"].first(),
        "session_close_reason": g["session_close_reason"].first(),
        "session_gap_affected": g["session_gap_affected"].first(),
        "has_create": g["is_create_ok"].max().astype(bool),
        "has_release": g["is_release_marker"].max().astype(bool),
        "n_modify": g["op"].apply(lambda x: int((x == "modify").sum())),
        "n_error": g["status_code"].apply(
            lambda x: int(x.astype(str).str.match(r"[45]\d\d").fillna(False).sum())),
        "n_409": g["status_code"].apply(lambda x: int((x.astype(str) == "409").sum())),
        "n_500": g["status_code"].apply(lambda x: int((x.astype(str) == "500").sum())),
        "rtt_median": g["rtt_ms"].median(),
        "rtt_p90": g["rtt_ms"].quantile(0.9),
        "rtt_max": g["rtt_ms"].max(),
        "rtt_sum": g["rtt_ms"].sum(),
        "n_pods": g["req_pod"].nunique(),
        "replicaset": g["replicaset"].agg(lambda x: x.mode().iat[0] if len(x.mode()) else None),
        "dnn": g["dnn"].agg(lambda x: x.dropna().iat[0] if x.notna().any() else None),
        "op_sequence": g["op"].apply(lambda x: ">".join(x.astype(str))),
        "n_setup": g["session_phase"].apply(lambda x: int((x == "setup").sum())),
        "n_teardown": g["session_phase"].apply(lambda x: int((x == "teardown").sum())),
    })
    sess["session_complete"] = sess["has_create"] & sess["has_release"]

    # create RTT-je kulon (3. fazis)
    creates = s[s["is_create_ok"]].drop_duplicates("session_key").set_index("session_key")
    sess["create_rtt"] = creates["rtt_ms"]

    # a create utani tranzakciok median RTT-je (3. fazis celvaltozoja)
    rest = s[~s["is_create_ok"]]
    sess["rest_rtt_median"] = rest.groupby("session_key", observed=True)["rtt_ms"].median()
    sess["rest_n"] = rest.groupby("session_key", observed=True).size()

    if "is_anomaly_abs" in s.columns:
        sess["n_anomaly_abs"] = g["is_anomaly_abs"].sum().astype(int)
        sess["anomaly_ratio"] = sess["n_anomaly_abs"] / sess["session_length"]
    return sess.sort_values("start_time")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--threshold-s", type=float, default=None)
    args = ap.parse_args()

    ensure_dirs()
    built, gaps, threshold, _ = build_all(args.parquet, args.threshold_s, plot=False)
    print(f"Inaktivitasi kuszob: {threshold:,.0f} s ({threshold / 3600:.2f} h)")

    tx = add_transaction_features(built)
    tx = add_group_iqr_flags(tx)
    sess = build_session_table(tx)

    header("SZARMAZTATOTT MEZOK (1.1)")
    sub("Tranzakcio szint")
    cols = ["session_key", "seq_in_session", "seq_reverse", "t_since_session_start",
            "t_since_prev_in_session", "session_length", "session_duration_s",
            "is_first", "is_last", "session_complete", "session_gap_affected",
            "is_anomaly_abs", "group_iqr_threshold", "replicaset"]
    print(tx[cols].dtypes.to_string())
    sub("Minta (egy teljes munkamenet)")
    sample_key = sess[sess["session_complete"]].index[0]
    print(tx[tx["session_key"] == sample_key][
        ["start_time", "op", "status_code", "rtt_ms", "seq_in_session",
         "seq_reverse", "t_since_prev_in_session", "is_anomaly_abs"]].to_string(index=False))

    tx.to_parquet(TRANSACTIONS_PARQUET, index=True)
    sess.to_parquet(SESSIONS_PARQUET, index=True)
    print(f"\n  [kiirva] {TRANSACTIONS_PARQUET}  ({len(tx):,} sor)")
    print(f"  [kiirva] {SESSIONS_PARQUET}  ({len(sess):,} sor)")


if __name__ == "__main__":
    main()
