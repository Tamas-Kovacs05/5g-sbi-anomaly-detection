"""
Munkamenet-rekonstrukcio: kulcskepzes, instance-szegmentalas, hezagkezeles.

A spec 0.1-0.3 pontja:

  0.1  A kulcs `imsi_hash` + `pdu_session_id`, a path-bol (illetve a create
       valaszanak Location fejlecebol) kinyert sm-context azonositoval
       keresztellenorizve.
  0.2  A PDU Session ID ujrafelhasznalhato, ezert a munkamenet lezarul, ha
         - a NAS szintu release (release command / complete / request) vagy a
           HTTP `release` vegpont megjelenik, VAGY
         - ugyanazon a kulcson uj `sm-contexts` create (201) erkezik, VAGY
         - az utolso tranzakcio ota eltelt ido meghaladja a kuszobot.
       Minden lezaras utan uj `session_instance_id` indul.
  0.3  A kuszob nem tippelt szam, hanem az adatbol vezetjuk le: eloszor
       megmerjuk, meddig ernek a BIZONYITHATOAN munkameneten beluli szunetek
       (create-horgonyzott szegmensekben), majd az e folott levo legmelyebb
       KDE-volgybe tesszuk a kuszobot.

A globalis adathezagokat kulon jeloljuk (`split_reason = 'data_gap'`), a
`session_gap_affected` zaszlo teszi kizarhatova az erintett munkameneteket.

Hasznalat:
    python src/08_sessions/session_builder.py
    python src/08_sessions/session_builder.py --threshold-s 3600
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import (DEFAULT_PARQUET, describe, ensure_dirs, header,
                     load_transactions, savefig, sub)

# a munkamenet kulcsa (a session_instance_id nelkul)
KEY_COLS = ["imsi_hash", "psi"]

# ennel nagyobb globalis szunet szamit adathezagnak
DATA_GAP_MIN_H = 6.0

# a release utan meg a lezarasi farokhoz tartozo muveletek
RELEASE_TAIL_OPS = {"notify", "modify", "release"}
RELEASE_TAIL_S = 5.0


# --------------------------------------------------------------------------
# 0.3  Inaktivitasi kuszob levezetese az adatbol
# --------------------------------------------------------------------------

def within_key_gaps(tx: pd.DataFrame) -> pd.Series:
    """Ugyanazon a kulcson egymast koveto tranzakciok idokulonbsege (s)."""
    keyed = tx.dropna(subset=KEY_COLS).sort_values("start_time")
    dt = keyed.groupby(KEY_COLS, dropna=True, observed=True)["start_time"].diff()
    return dt.dt.total_seconds().dropna()


def intra_session_gap_ceiling(tx: pd.DataFrame, q: float = 0.995) -> tuple[float, dict]:
    """Meddig ernek a bizonyithatoan munkameneten beluli szunetek?

    Referenciakent a create-horgonyzott szegmenseket hasznaljuk: ket egymast
    koveto create-201 kozott a tranzakciok ugyanahhoz a PDU munkamenethez
    tartoznak, tehat az itt merheto szunetek definicio szerint munkameneten
    beluliek. Ez adja az also korlatot a kuszobre -- enel kisebb kuszob
    bizonyithatoan valodi munkameneteket vagna kette.
    """
    k = tx.dropna(subset=KEY_COLS).sort_values("start_time").copy()
    k["dt"] = k.groupby(KEY_COLS, observed=True)["start_time"].diff().dt.total_seconds()
    k["seg"] = k["is_create_ok"].groupby([k["imsi_hash"], k["psi"]],
                                         observed=True).cumsum()
    anchored = k[k["seg"] >= 1]
    # az elso sor (maga a create) dt-je a szegmensek kozotti szunet -> kihagyjuk
    inner = anchored[~anchored["is_create_ok"]]["dt"].dropna()
    ceiling = float(inner.quantile(q))
    return ceiling, {
        "n_anchored_segments": int(anchored.groupby(
            KEY_COLS + ["seg"], observed=True).ngroups),
        "n_inner_gaps": int(len(inner)),
        "median_s": float(inner.median()),
        "p99_s": float(inner.quantile(0.99)),
        "ceiling_q": q,
        "ceiling_s": ceiling,
    }


def derive_inactivity_threshold(tx: pd.DataFrame, plot: bool = True,
                                ceiling_q: float = 0.995) -> tuple[float, dict]:
    """A kuszob = a legmelyebb KDE-volgy a munkameneten beluli szunetek folott.

    Visszaadja a kuszobot masodpercben es a levezetes reszleteit.
    """
    from scipy.signal import argrelextrema
    from scipy.stats import gaussian_kde

    gaps = within_key_gaps(tx)
    positive = gaps[gaps > 0]
    logs = np.log10(positive.values)

    ceiling, ceil_detail = intra_session_gap_ceiling(tx, ceiling_q)

    kde = gaussian_kde(logs, bw_method=0.15)
    grid = np.linspace(logs.min(), logs.max(), 2000)
    dens = kde(grid)

    peak_idx = argrelextrema(dens, np.greater, order=20)[0]
    valley_idx = argrelextrema(dens, np.less, order=20)[0]

    detail = {"n_gaps": int(len(positive)),
              "modes_s": [float(10 ** grid[i]) for i in peak_idx if dens[i] > 1e-3],
              "valleys_s": [float(10 ** grid[i]) for i in valley_idx],
              "intra_session": ceil_detail,
              "method": "KDE volgy a munkameneten beluli szunetek folott"}

    log_ceiling = np.log10(ceiling)
    above = [i for i in valley_idx if grid[i] > log_ceiling]
    if above:
        best = min(above, key=lambda i: dens[i])
        threshold = float(10 ** grid[best])
    else:
        threshold = float(ceiling * 2)
        detail["method"] = "tartalek: 2 x munkameneten beluli plafon"
    detail["threshold_s"] = threshold

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.hist(logs, bins=140, density=True, color="#c5d1de",
                label="inter-arrival (kulcson belul)")
        ax.plot(grid, dens, color="#1f4e79", lw=1.8, label="KDE")
        for i in peak_idx:
            if dens[i] > 1e-3:
                ax.axvline(grid[i], color="#2e7d32", ls=":", lw=1.0)
        ax.axvline(log_ceiling, color="#ef6c00", lw=1.8, ls="--",
                   label=f"munkameneten beluli plafon (P{ceiling_q * 100:g}) = {ceiling:,.0f} s")
        ax.axvline(np.log10(threshold), color="#c62828", lw=2.2,
                   label=f"inaktivitasi kuszob = {threshold / 3600:,.1f} h")
        ticks = [t for t in range(-3, 7) if logs.min() <= t <= logs.max()]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"$10^{{{t}}}$" for t in ticks])
        ax.set_xlabel("inter-arrival ido (s, log skala)")
        ax.set_ylabel("suruseg")
        ax.set_title("0.3  Az inaktivitasi kuszob levezetese "
                     "(imsi_hash + pdu_session_id kulcson belul)")
        ax.legend(fontsize=8)
        savefig(fig, "00_inaktivitasi_kuszob.png")
        plt.close(fig)

    return threshold, detail


def threshold_sensitivity(tx: pd.DataFrame, gaps: pd.DataFrame,
                          candidates=(1800, 3600, 7200, 6 * 3600,
                                      24 * 3600, 27 * 3600)) -> pd.DataFrame:
    """Erzekenysegvizsgalat: hogyan valtozik a munkamenet-kep a kuszobbel."""
    rows = []
    for t in candidates:
        built = build_sessions(tx, float(t), gaps)
        s = built.dropna(subset=["session_key"])
        size = s.groupby("session_key", observed=True).size()
        opened = s.drop_duplicates("session_key")["session_open_reason"]
        rows.append({
            "kuszob_s": t,
            "kuszob_h": round(t / 3600, 2),
            "munkamenet": len(size),
            "median_hossz": float(size.median()),
            "p90_hossz": float(size.quantile(0.9)),
            "inactivity_vagas": int((opened == "inactivity").sum()),
            "create_vagas": int((opened == "create").sum()),
            "release_vagas": int((opened == "release").sum()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Globalis adathezagok
# --------------------------------------------------------------------------

def find_data_gaps(tx: pd.DataFrame, min_hours: float = DATA_GAP_MIN_H) -> pd.DataFrame:
    """Olyan idoszakok, amikor az EGESZ adathalmazban nincs tranzakcio."""
    t = tx["start_time"].sort_values()
    dt = t.diff()
    mask = dt > pd.Timedelta(hours=min_hours)
    gaps = pd.DataFrame({
        "gap_start": t.shift(1)[mask].values,
        "gap_end": t[mask].values,
        "gap_hours": (dt[mask].dt.total_seconds() / 3600).values,
    })
    return gaps.sort_values("gap_hours", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 0.2  Instance-szegmentalas
# --------------------------------------------------------------------------

def build_sessions(tx: pd.DataFrame, threshold_s: float,
                   gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """`session_key`, `session_instance_id` es `split_reason` szamitasa.

    Egyetlen idorendi vegigjaras kulcsonkent. A hatarok prioritasa:
        data_gap > create > release > inactivity
    A kulcs nelkuli tranzakciok `session_key` erteke NaN marad.
    """
    out = tx.sort_values("start_time").copy()
    has_key = out["imsi_hash"].notna() & out["psi"].notna()
    work = out[has_key].copy()

    gap_bounds = []
    if gaps is not None and len(gaps):
        gap_bounds = list(zip(gaps["gap_start"], gaps["gap_end"]))

    reasons = np.empty(len(work), dtype=object)
    instances = np.zeros(len(work), dtype=int)

    key_arr = list(zip(work["imsi_hash"].values, work["psi"].values))
    t_arr = work["start_time"].values
    op_arr = work["op"].values
    create_arr = work["is_create_ok"].values
    release_arr = work["is_release_marker"].values

    state: dict = {}
    for i in range(len(work)):
        key = key_arr[i]
        st = state.get(key)
        reason = None
        if st is None:
            reason = "first"
            st = {"instance": 0, "prev_t": None, "release_at": None}
        else:
            prev_t = st["prev_t"]
            dt_s = (t_arr[i] - prev_t) / np.timedelta64(1, "s")
            crosses = any(prev_t <= gs and t_arr[i] >= ge for gs, ge in gap_bounds)
            if crosses:
                reason = "data_gap"
            elif create_arr[i]:
                reason = "create"
            elif st["release_at"] is not None:
                since_release = (t_arr[i] - st["release_at"]) / np.timedelta64(1, "s")
                if op_arr[i] not in RELEASE_TAIL_OPS or since_release > RELEASE_TAIL_S:
                    reason = "release"
            if reason is None and dt_s > threshold_s:
                reason = "inactivity"

        if reason is not None:
            st["instance"] += 1
            st["release_at"] = None
        if release_arr[i]:
            st["release_at"] = t_arr[i]
        st["prev_t"] = t_arr[i]
        state[key] = st

        reasons[i] = reason
        instances[i] = st["instance"]

    work["split_reason"] = reasons
    work["session_instance_id"] = instances
    work["session_key"] = (work["imsi_hash"].astype(str) + "|"
                           + work["psi"].astype(int).astype(str) + "|"
                           + work["session_instance_id"].astype(str))

    grp = work.groupby("session_key", observed=True)
    work["session_open_reason"] = grp["split_reason"].transform("first")

    firsts = work.drop_duplicates("session_key")[
        KEY_COLS + ["session_key", "split_reason", "start_time"]].sort_values("start_time")
    firsts["next_open_reason"] = firsts.groupby(KEY_COLS, observed=True)[
        "split_reason"].shift(-1)
    work["session_close_reason"] = work["session_key"].map(
        firsts.set_index("session_key")["next_open_reason"]).fillna("censored")

    work["session_gap_affected"] = ((work["session_open_reason"] == "data_gap")
                                    | (work["session_close_reason"] == "data_gap"))

    cols = ["session_key", "session_instance_id", "split_reason",
            "session_open_reason", "session_close_reason", "session_gap_affected"]
    for c in cols:
        out[c] = work[c]
    out["has_session_key"] = has_key
    return out


# --------------------------------------------------------------------------
# 0.1  Kereszt-ellenorzes: path-azonosito vs. strukturalt mezok
# --------------------------------------------------------------------------

def crosscheck_key(tx: pd.DataFrame) -> dict:
    both = tx[tx["psi_from_path"].notna() & tx["psi_from_field"].notna()]
    imsi_map = tx.dropna(subset=["imsi_from_path", "imsi_hash"])
    per_raw = imsi_map.groupby("imsi_from_path", observed=True)["imsi_hash"].nunique()
    per_hash = imsi_map.groupby("imsi_hash", observed=True)["imsi_from_path"].nunique()
    return {
        "psi_both_sources": int(len(both)),
        "psi_mismatch": int((both["psi_from_path"] != both["psi_from_field"]).sum()),
        "imsi_raw_distinct": int(per_raw.size),
        "imsi_hash_distinct": int(per_hash.size),
        "imsi_raw_to_hash_1to1": bool((per_raw == 1).all()),
        "imsi_hash_to_raw_1to1": bool((per_hash == 1).all()),
        "psi_source_counts": tx["psi_source"].value_counts().to_dict(),
    }


def build_all(parquet_path=DEFAULT_PARQUET, threshold_s: float | None = None,
              plot: bool = True, verbose: bool = True):
    """Teljes lanc: betoltes -> kuszob -> hezagok -> szegmentalas."""
    tx = load_transactions(parquet_path, verbose=verbose)
    gaps = find_data_gaps(tx)
    if threshold_s is None:
        threshold_s, detail = derive_inactivity_threshold(tx, plot=plot)
    else:
        detail = {"method": "kezi parameter", "threshold_s": threshold_s}
    built = build_sessions(tx, threshold_s, gaps)
    return built, gaps, threshold_s, detail


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--threshold-s", type=float, default=None,
                    help="inaktivitasi kuszob (s); alapertelmezetten az adatbol levezetve")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--sensitivity", action="store_true",
                    help="erzekenysegvizsgalat tobb kuszobre")
    args = ap.parse_args()

    ensure_dirs()
    tx = load_transactions(args.parquet)

    header("0.1  KULCSKEPZES ES KERESZT-ELLENORZES")
    cc = crosscheck_key(tx)
    print(f"  PSI forras eloszlas:            {cc['psi_source_counts']}")
    print(f"  path ES mezo is ad PSI-t:       {cc['psi_both_sources']:,} tranzakcio")
    print(f"  ebbol eltero:                   {cc['psi_mismatch']:,}")
    print(f"  path IMSI -> imsi_hash 1:1:     {cc['imsi_raw_to_hash_1to1']} "
          f"({cc['imsi_raw_distinct']} raw / {cc['imsi_hash_distinct']} hash)")
    n_key = int((tx["imsi_hash"].notna() & tx["psi"].notna()).sum())
    print(f"  kulcsolhato tranzakcio:         {n_key:,} / {len(tx):,} "
          f"({n_key / len(tx) * 100:.2f}%)")

    header("0.3  INAKTIVITASI KUSZOB")
    if args.threshold_s is not None:
        threshold, detail = args.threshold_s, {"method": "kezi parameter"}
    else:
        threshold, detail = derive_inactivity_threshold(tx, plot=not args.no_plot)
    print(f"  modszer: {detail.get('method')}")
    if "modes_s" in detail:
        print(f"  modusok:  {[f'{p:,.2f}s' for p in detail['modes_s']]}")
        print(f"  volgyek:  {[f'{p:,.2f}s' for p in detail['valleys_s']]}")
        isd = detail["intra_session"]
        print(f"  create-horgonyzott szegmens:    {isd['n_anchored_segments']:,}")
        print(f"  ezeken beluli szunet mediana:   {isd['median_s']:,.2f} s")
        print(f"  ezeken beluli szunet P99:       {isd['p99_s']:,.1f} s")
        print(f"  -> munkameneten beluli plafon:  {isd['ceiling_s']:,.1f} s")
    print(f"  KUSZOB:  {threshold:,.0f} s  ({threshold / 3600:,.2f} ora)")
    print("  " + describe(within_key_gaps(tx), "kulcson beluli inter-arrival (s): "))

    header("ADATHEZAGOK")
    gaps = find_data_gaps(tx)
    print(gaps.to_string(index=False))

    header("MUNKAMENET-SZEGMENTALAS")
    built = build_sessions(tx, threshold, gaps)
    starts = built.dropna(subset=["session_key"]).drop_duplicates("session_key")
    print(f"  munkamenet:                     {built['session_key'].nunique():,}")
    sub("Nyito ok eloszlas")
    print(starts["session_open_reason"].value_counts(dropna=False).to_string())
    sub("Zaro ok eloszlas")
    print(starts["session_close_reason"].value_counts(dropna=False).to_string())
    print(f"\n  adathezag altal erintett:       "
          f"{int(starts['session_gap_affected'].sum()):,} munkamenet")

    if args.sensitivity:
        header("KUSZOB-ERZEKENYSEG")
        print(threshold_sensitivity(tx, gaps).to_string(index=False))


if __name__ == "__main__":
    main()
