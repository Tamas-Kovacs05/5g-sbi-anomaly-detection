"""
0. fazis: megvalosithatosagi riport es kapuk (spec 0.4-0.5).

Ez a script dont arrol, hogy a tobbi fazis egyaltalan elindulhat-e.

Kiirja:
  - hany egyedi munkamenet rekonstrualhato
  - tranzakcio/munkamenet eloszlas (min, median, P90, max + hisztogram)
  - hany munkamenet teljes (create -> ... -> release)
  - hany csonka (nincs create / nincs release / egyik sincs)
  - hany munkamenetet erint adathezag
  - munkamenet-hossz (ido) eloszlasa
  - munkamenetek szama IMSI-nkent

Vegul kiertekeli a 0.5 kapukat.

Hasznalat:
    python src/08_sessions/feasibility.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import (FIGURE_DIR, describe, ensure_dirs, header, load_built,
                     savefig, sub)

GATES = [
    ("Rekonstrualhato munkamenet >= 500", "a fazis nem indul"),
    ("A munkamenetek >= 30%-aban >= 5 tranzakcio", "a 2. es 3. fazis kimarad"),
    ("Teljes eletciklus >= 200", "az 1.3 (fazisonkenti profil) kimarad"),
    ("Hezag altal erintett munkamenet < 50%", "minden trend-elemzes gyanus"),
]


def report(tx: pd.DataFrame, sess: pd.DataFrame, plot: bool = True) -> dict:
    n_sess = len(sess)
    length = sess["session_length"]
    dur = sess["session_duration_s"]

    header("0.4  MEGVALOSITHATOSAGI RIPORT")

    sub("Alapszamok")
    keyed = tx["session_key"].notna()
    print(f"  tranzakcio osszesen:            {len(tx):,}")
    print(f"  ebbol munkamenethez rendelheto: {int(keyed.sum()):,} "
          f"({keyed.mean() * 100:.2f}%)")
    print(f"  rekonstrualt munkamenet:        {n_sess:,}")
    print(f"  egyedi IMSI:                    {sess['imsi_hash'].nunique()}")
    print(f"  egyedi (IMSI, PSI) kulcs:       "
          f"{sess.groupby(['imsi_hash', 'psi'], observed=True).ngroups}")

    sub("Tranzakcio / munkamenet eloszlas")
    q = length.quantile([0.25, 0.5, 0.75, 0.9, 0.99])
    print(f"  min={length.min()}  median={length.median():.0f}  "
          f"P75={q[0.75]:.0f}  P90={q[0.9]:.0f}  P99={q[0.99]:.0f}  max={length.max()}")
    print(f"  atlag={length.mean():.1f}  osszes tranzakcio={int(length.sum()):,}")
    buckets = pd.cut(length, [0, 1, 2, 4, 7, 10, 20, 50, 100, np.inf],
                     labels=["1", "2", "3-4", "5-7", "8-10", "11-20",
                             "21-50", "51-100", "100+"])
    tab = buckets.value_counts().sort_index().rename("munkamenet").to_frame()
    tab["%"] = (tab["munkamenet"] / n_sess * 100).round(2)
    tab["tranzakcio"] = length.groupby(buckets, observed=False).sum()
    print(tab.to_string())

    sub("Eletciklus-teljesseg")
    complete = int(sess["session_complete"].sum())
    no_create = int((~sess["has_create"]).sum())
    no_release = int((~sess["has_release"]).sum())
    neither = int((~sess["has_create"] & ~sess["has_release"]).sum())
    print(f"  teljes (create ES release):     {complete:,} ({complete / n_sess * 100:.1f}%)")
    print(f"  nincs create:                   {no_create:,}")
    print(f"  nincs release-jelolo:           {no_release:,}")
    print(f"  egyik sincs:                    {neither:,}")
    print("\n  Megjegyzes: a lezarast a NAS uzenetek jelolik (release command /")
    print("  complete / request); a HTTP /release vegpontot csak "
          f"{int(tx['op'].eq('release').sum())} tranzakcio hasznalja.")

    sub("Adathezag hatasa")
    affected = int(sess["session_gap_affected"].sum())
    print(f"  hezag altal erintett:           {affected:,} "
          f"({affected / n_sess * 100:.2f}%)")
    print(f"  nyito ok = data_gap:            "
          f"{int((sess['session_open_reason'] == 'data_gap').sum()):,}")
    print(f"  zaro ok  = data_gap:            "
          f"{int((sess['session_close_reason'] == 'data_gap').sum()):,}")
    print(f"  csonka a megfigyeles szelen:    "
          f"{int((sess['session_close_reason'] == 'censored').sum()):,}")

    sub("Munkamenet-hossz idoben")
    print("  " + describe(dur, "session_duration_s: "))
    print(f"  0-10 s:     {int((dur <= 10).sum()):>6,}")
    print(f"  10 s - 1 h: {int(((dur > 10) & (dur <= 3600)).sum()):>6,}")
    print(f"  1 h - 6 h:  {int(((dur > 3600) & (dur <= 6 * 3600)).sum()):>6,}")
    print(f"  6 h felett: {int((dur > 6 * 3600).sum()):>6,}")

    sub("Munkamenet IMSI-nkent")
    per_imsi = sess.groupby("imsi_hash", observed=True).agg(
        munkamenet=("session_length", "size"),
        tranzakcio=("session_length", "sum"),
        median_hossz=("session_length", "median"),
        psi_db=("psi", "nunique"))
    per_imsi = per_imsi.sort_values("munkamenet", ascending=False)
    print(per_imsi.to_string())
    print(f"\n  IMSI-nkenti munkamenetszam: min={per_imsi['munkamenet'].min()}  "
          f"median={per_imsi['munkamenet'].median():.0f}  "
          f"max={per_imsi['munkamenet'].max()}")

    sub("Nyito / zaro ok")
    print(pd.crosstab(sess["session_open_reason"],
                      sess["session_close_reason"]).to_string())

    if plot:
        _figures(sess, length, dur)

    return {
        "n_sessions": n_sess,
        "share_ge5": float((length >= 5).mean()),
        "n_complete": complete,
        "share_gap": float(affected / n_sess),
    }


def _figures(sess: pd.DataFrame, length: pd.Series, dur: pd.Series) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(length, bins=np.logspace(0, np.log10(max(length.max(), 10)), 40),
                 color="#1f4e79")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("tranzakcio / munkamenet")
    axes[0].set_ylabel("munkamenet")
    axes[0].set_title("Munkamenet-hossz (tranzakcio)")

    positive = dur[dur > 0]
    axes[1].hist(positive, bins=np.logspace(np.log10(positive.min()),
                                            np.log10(positive.max()), 40),
                 color="#2e7d32")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("munkamenet hossza (s)")
    axes[1].set_title("Munkamenet-hossz (ido)")

    per_imsi = sess.groupby("imsi_hash", observed=True).size().sort_values()
    axes[2].barh(range(len(per_imsi)), per_imsi.values, color="#ef6c00")
    axes[2].set_yticks(range(len(per_imsi)))
    axes[2].set_yticklabels([h[:8] for h in per_imsi.index], fontsize=7)
    axes[2].set_xlabel("munkamenet")
    axes[2].set_title("Munkamenet IMSI-nkent (19 IMSI)")
    fig.suptitle("0.4  Megvalosithatosagi riport", fontsize=12)
    savefig(fig, "01_megvalosithatosag.png")
    plt.close(fig)


def gates(stats: dict) -> bool:
    header("0.5  KAPUK")
    results = [
        (GATES[0][0], stats["n_sessions"] >= 500,
         f"{stats['n_sessions']:,} munkamenet", GATES[0][1]),
        (GATES[1][0], stats["share_ge5"] >= 0.30,
         f"{stats['share_ge5'] * 100:.1f}% >= 5 tranzakcio", GATES[1][1]),
        (GATES[2][0], stats["n_complete"] >= 200,
         f"{stats['n_complete']:,} teljes eletciklus", GATES[2][1]),
        (GATES[3][0], stats["share_gap"] < 0.50,
         f"{stats['share_gap'] * 100:.2f}% erintett", GATES[3][1]),
    ]
    width = max(len(r[0]) for r in results)
    for name, ok, value, consequence in results:
        flag = "TELJESUL" if ok else "NEM"
        print(f"  [{flag:8s}] {name:<{width}}  {value}")
        if not ok:
            print(f"{'':13s}-> {consequence}")
    all_ok = all(r[1] for r in results)
    print(f"\n  Osszegzes: {'minden kapu teljesul, a fazisok indithatok' if all_ok else 'legalabb egy kapu bukik -- lasd fent'}")
    return all_ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    stats = report(tx, sess, plot=not args.no_plot)
    gates(stats)


if __name__ == "__main__":
    main()
