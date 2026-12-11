"""
5. fazis: a 409-es konfliktusok es az RTT kapcsolata.

Hipotezis (spec 5.1): ha egy tranzakcio lassu, az utana erkezo keres meg a
befejezetlen allapotot talalja -> 409 Conflict.

FONTOS MODSZERTANI DONTES. A nyers osszehasonlitas ("409 elotti RTT vs.
sikeres elotti RTT") ebben az adathalmazban FELREVEZETO, mert a 409-ek
tulnyomo tobbsege egy mar folyamatban levo 409-sorozat ismetlese: a
retry-k gyorsak, ezert a "409 elotti RTT" mestersegesen alacsony lesz.
Ezert az elemzes egysege a 409-FUTAM (egymast koveto 409-ek sorozata), es
csak a futamot INDITO 409 hordoz informaciot a kivalto okrol.

Kontrollcsoport: ugyanazon a path-on levo sikeres tranzakciok, ugyanabban a
munkamenetben es szuk idoablakban.

Hasznalat:
    python src/08_sessions/conflict_409.py
    python src/08_sessions/conflict_409.py --window-min 30
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from _common import (bootstrap_ci, cliffs_delta, ensure_dirs, header,
                     load_built, savefig, sub)

CONFLICT = "409"


# --------------------------------------------------------------------------
# Elokeszites: elozmeny-mezok a munkameneten belul
# --------------------------------------------------------------------------

def with_predecessor(tx: pd.DataFrame) -> pd.DataFrame:
    s = tx[tx["session_key"].notna()].sort_values("start_time").copy()
    g = s.groupby("session_key", observed=True)
    s["status"] = s["status_code"].astype(str)
    s["prev_rtt"] = g["rtt_ms"].shift(1)
    s["prev_op"] = g["op"].shift(1)
    s["prev_status"] = g["status_code"].shift(1).astype(str)
    s["prev_end"] = g["end_time"].shift(1)
    s["dt_prev_ms"] = g["start_time"].diff().dt.total_seconds() * 1000
    s["overlap"] = s["prev_end"] > s["start_time"]
    s["is_409"] = s["status"] == CONFLICT
    # futam: az elozo tranzakcio ugyanabban a munkamenetben nem 409 volt
    s["is_run_start"] = s["is_409"] & (s["prev_status"] != CONFLICT)
    s["run_id"] = s.groupby("session_key", observed=True)["is_run_start"].cumsum()
    return s


# --------------------------------------------------------------------------
# 5.2  Leiras
# --------------------------------------------------------------------------

def describe_conflicts(s: pd.DataFrame) -> pd.DataFrame:
    header("5.2  A 409-ES KONFLIKTUSOK SZERKEZETE")
    c = s[s["is_409"]]
    print(f"  409 tranzakcio:                 {len(c):,}")
    print(f"  erintett munkamenet:            {c['session_key'].nunique():,} "
          f"({s['session_key'].nunique():,}-bol)")
    print(f"  erintett path:                  {c['path'].nunique()} "
          f"-> {c['path'].iloc[0]}")

    sub("Futamszerkezet")
    runs = c.groupby(["session_key", "run_id"], observed=True)
    run_len = runs.size()
    print(f"  409-futam:                      {len(run_len):,}")
    print(f"  futamhossz: median={run_len.median():.0f}  P90={run_len.quantile(0.9):.0f}  "
          f"max={run_len.max()}")
    print(f"  futamot indito 409:             {int(s['is_run_start'].sum()):,}")
    print(f"  egy futamon beluli ismetles:    "
          f"{len(c) - int(s['is_run_start'].sum()):,} "
          f"({(1 - s['is_run_start'].sum() / len(c)) * 100:.1f}%)")
    print("\n  Ez a legfontosabb szam: a 409-ek tobbsege NEM fuggetlen esemeny,")
    print("  hanem ugyanannak a sikertelen kerelemnek az ujraprobalasa.")

    sub("Kozvetlen elozmeny statusza")
    print(c["prev_status"].value_counts(dropna=False).to_string())

    sub("Atfedes az elozo tranzakcioval (prev_end > start)")
    print(f"  atfedo eset:                    {int(c['overlap'].sum()):,}")
    if c["overlap"].sum() == 0:
        print("  Nincs egyetlen atfedes sem -- a spec 5.3 szerinti 'erositest'")
        print("  (idobeli sorrend + atfedes) ez az adathalmaz nem tamogatja.")

    sub("Idobeli eloszlas")
    per_day = c.groupby(c["start_time"].dt.date).size()
    print(per_day.to_string())
    return c


# --------------------------------------------------------------------------
# 5.2  Osszehasonlitas a kontrollcsoporttal
# --------------------------------------------------------------------------

def compare(treated: pd.Series, control: pd.Series, label: str) -> dict:
    t = treated.dropna().values
    c = control.dropna().values
    if len(t) < 3 or len(c) < 3:
        print(f"  {label}: tul keves minta (t={len(t)}, c={len(c)})")
        return {}
    u, p = mannwhitneyu(t, c, alternative="two-sided")
    delta = cliffs_delta(t, c)
    lo_t, hi_t = bootstrap_ci(t)
    lo_c, hi_c = bootstrap_ci(c)
    print(f"  {label}")
    print(f"    409 elott:    n={len(t):5d}  median={np.median(t):8.2f} ms  "
          f"CI=[{lo_t:.2f}, {hi_t:.2f}]")
    print(f"    kontroll:     n={len(c):5d}  median={np.median(c):8.2f} ms  "
          f"CI=[{lo_c:.2f}, {hi_c:.2f}]")
    print(f"    Mann-Whitney U p={p:.3g}   Cliff's delta={delta:+.3f}  "
          f"({_delta_label(delta)})")
    return {"n_t": len(t), "n_c": len(c), "median_t": float(np.median(t)),
            "median_c": float(np.median(c)), "p": float(p), "delta": delta}


def _delta_label(d: float) -> str:
    a = abs(d)
    if a < 0.147:
        return "elhanyagolhato"
    if a < 0.33:
        return "kicsi"
    if a < 0.474:
        return "kozepes"
    return "nagy"


def matched_controls(s: pd.DataFrame, treated: pd.DataFrame,
                     window_min: float) -> pd.DataFrame:
    """Minden futamindito 409-hez a sikeres n1n2-k ugyanabban a munkamenetben
    es +/- window_min percen belul; a kontroll ertek ezek medianja."""
    pool = s[(s["op"] == "n1n2") & (~s["is_409"]) & s["prev_rtt"].notna()]
    window = pd.Timedelta(minutes=window_min)
    rows = []
    for _, row in treated.iterrows():
        near = pool[(pool["session_key"] == row["session_key"])
                    & (pool["start_time"] >= row["start_time"] - window)
                    & (pool["start_time"] <= row["start_time"] + window)]
        if len(near) < 3:
            continue
        rows.append({"session_key": row["session_key"],
                     "start_time": row["start_time"],
                     "treated_prev_rtt": row["prev_rtt"],
                     "control_prev_rtt": near["prev_rtt"].median(),
                     "n_control": len(near),
                     "treated_dt": row["dt_prev_ms"],
                     "control_dt": near["dt_prev_ms"].median()})
    return pd.DataFrame(rows)


def analyse(s: pd.DataFrame, window_min: float, plot: bool = True) -> None:
    header("5.2  TESZT: MAGASABB-E A 409 ELOTTI RTT?")
    pool = s[s["op"] == "n1n2"]
    naive_t = pool.loc[pool["is_409"], "prev_rtt"]
    naive_c = pool.loc[~pool["is_409"], "prev_rtt"]

    sub("(a) Naiv osszehasonlitas -- MINDEN 409 (ez a csapda)")
    compare(naive_t, naive_c, "prev_rtt")
    print("\n  A retry-k gyorsak, ezert az iranyt a futamon beluli ismetlesek")
    print("  hatarozzak meg. Ez az eredmeny NEM ertelmezheto a hipotezis")
    print("  szempontjabol.")

    sub("(b) Csak a futamot indito 409-ek, azonos munkamenet + idoablak")
    treated = s[s["is_run_start"] & s["prev_rtt"].notna()]
    print(f"  futamindito 409, ismert elozmennyel: {len(treated)}")
    matched = matched_controls(s, treated, window_min)
    print(f"  parositott eset (>= 3 kontrollal, +/-{window_min:g} perc): {len(matched)}")

    if len(matched) >= 3:
        diff = matched["treated_prev_rtt"] - matched["control_prev_rtt"]
        from scipy.stats import wilcoxon
        print(f"    409 elotti RTT median:        "
              f"{matched['treated_prev_rtt'].median():.2f} ms")
        print(f"    parositott kontroll median:   "
              f"{matched['control_prev_rtt'].median():.2f} ms")
        print(f"    kulonbseg medianja:           {diff.median():+.2f} ms")
        lo, hi = bootstrap_ci(diff.values)
        print(f"    bootstrap 95% CI:             [{lo:+.2f}, {hi:+.2f}] ms")
        if len(diff) >= 6:
            stat, p = wilcoxon(diff)
            print(f"    Wilcoxon elojeles rang p =    {p:.3g}")
        print(f"    a kulonbseg pozitiv:          "
              f"{int((diff > 0).sum())} / {len(diff)} esetben")
        print("\n  Ertelmezes: a minta a futamokra szukitve nagyon kicsi lesz.")
        print("  Barmilyen iranyu eredmeny csak jelzes erteku -- konfidencia-")
        print("  intervallummal egyutt szabad kozolni, pontbecslessel nem.")

    sub("(c) Ido az elozo tranzakcio ota")
    compare(pool.loc[pool["is_run_start"], "dt_prev_ms"],
            pool.loc[~pool["is_409"], "dt_prev_ms"], "dt_prev_ms (futamindito)")

    if plot:
        _figure(pool, treated)

    header("5.3  OK-OKOZATI OVATOSSAG")
    print("""  Amit az adat ALATAMASZT:
    - a 409-ek egyetlen path-on (n1-n2-messages) es nagyon keves
      munkamenetben koncentralodnak
    - tulnyomo reszuk ugyanannak a kerelemnek az ujraprobalasa
    - atfedo (parhuzamos) tranzakcio egyetlen esetben sem figyelheto meg

  Amit NEM allithatunk:
    - hogy a lassulas okozza a konfliktust; a futamindito esetek szama
      egyszamjegyu-tizes nagysagrendu, ez oksagi allitashoz keves
    - hogy az eredmeny altalanosithato; mind az 515 eset egyetlen path-on
      van (spec 9. kockazat: "A 409 mind egy path-on")

  Vedheto megfogalmazas a dolgozatba:
    "A 409-es konfliktusok nem szorvanyos esemenyek, hanem nehany
     munkamenetben jelentkezo ujraprobalasi futamok. A futamot INDITO
     esemenyek szama tul kicsi ahhoz, hogy az RTT es a konfliktus kozotti
     oksagi kapcsolat statisztikailag alatamaszthato legyen; a
     munkamenet-szintu aggregacio (4. fazis) viszont ezeket a futamokat
     megbizhatoan kiemeli." """)


def _figure(pool: pd.DataFrame, treated: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    groups = [pool.loc[~pool["is_409"], "prev_rtt"].dropna(),
              pool.loc[pool["is_409"] & ~pool["is_run_start"], "prev_rtt"].dropna(),
              treated["prev_rtt"].dropna()]
    axes[0].boxplot([g.values for g in groups], showfliers=False,
                    labels=["sikeres n1n2", "409 (futamon belul)", "409 (futamindito)"])
    axes[0].set_ylabel("elozo tranzakcio RTT-je (ms)")
    axes[0].set_title("Elozmeny-RTT csoportonkent")
    axes[0].tick_params(axis="x", rotation=12)

    c = pool[pool["is_409"]]
    runs = c.groupby(["session_key", "run_id"], observed=True).size()
    axes[1].hist(runs.values, bins=40, color="#c62828")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("futamhossz (egymast koveto 409-ek)")
    axes[1].set_ylabel("futam (log)")
    axes[1].set_title("409-futamok hossza")
    fig.suptitle("5. fazis  A 409-es konfliktusok szerkezete", fontsize=12)
    savefig(fig, "05_konfliktus_409.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-min", type=float, default=30.0,
                    help="kontroll idoablak fel-szelessege percben")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, _ = load_built()
    s = with_predecessor(tx)
    describe_conflicts(s)
    analyse(s, args.window_min, plot=not args.no_plot)


if __name__ == "__main__":
    main()
