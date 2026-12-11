"""
1. fazis: a munkamenet-struktura leirasa (spec 1.2-1.3). Modellezes meg nincs.

  1.2  Muveletszekvencia-mintazatok: milyen sorozatok fordulnak elo, mennyire
       szabalyos a forgalom, van-e a semanak ellentmondo munkamenet.
  1.3  Fazisonkenti RTT-profil: RTT muvelettipusonkent, majd RTT vs.
       `seq_in_session` es `seq_reverse` -- kizarolag azonos muvelettipuson
       belul, kulonben a muvelettipus dominal.

Hasznalat:
    python src/08_sessions/structure.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import ensure_dirs, header, load_built, savefig, sub

# a create-bol indulo, szabalyos eletciklus varhato semaja
EXPECTED_FIRST = "create"
POSITION_BUCKETS = [0, 1, 3, 6, 10, np.inf]
POSITION_LABELS = ["1", "2-3", "4-6", "7-10", "11+"]


# --------------------------------------------------------------------------
# 1.2  Muveletszekvencia-mintazatok
# --------------------------------------------------------------------------

def sequence_patterns(sess: pd.DataFrame, top: int = 10) -> None:
    header("1.2  MUVELETSZEKVENCIA-MINTAZATOK")

    sub(f"A {top} leggyakoribb szekvencia")
    counts = sess["op_sequence"].value_counts()
    tab = counts.head(top).rename("munkamenet").to_frame()
    tab["%"] = (tab["munkamenet"] / len(sess) * 100).round(2)
    tab["hossz"] = [len(s.split(">")) for s in tab.index]
    print(tab.to_string())
    print(f"\n  egyedi szekvencia osszesen:     {counts.size:,}")
    print(f"  a top {top} lefedettsege:          "
          f"{counts.head(top).sum() / len(sess) * 100:.1f}% a munkamenetekbol")

    sub("Szabalytalansagok")
    starts_with_create = sess["op_sequence"].str.startswith(EXPECTED_FIRST)
    release_wo_create = sess["has_release"] & ~sess["has_create"]
    single = sess["session_length"] == 1
    print(f"  create-tel kezdodik:            {int(starts_with_create.sum()):,} "
          f"({starts_with_create.mean() * 100:.1f}%)")
    print(f"  release create nelkul:          {int(release_wo_create.sum()):,}")
    print(f"  egyetlen tranzakcios:           {int(single.sum()):,}")
    print(f"  hibas statuszt tartalmaz (4xx/5xx): "
          f"{int((sess['n_error'] > 0).sum()):,}")

    sub("Mennyire szabalyos a forgalom?")
    # a create-tel indulo munkamenetek inditasi kozei
    c = sess[sess["has_create"]].sort_values("start_time")
    delta = c.groupby(["imsi_hash", "psi"], observed=True)["start_time"].diff()
    delta_s = delta.dt.total_seconds().dropna()
    within_1h = ((delta_s > 3500) & (delta_s < 3700)).mean()
    print(f"  ket egymast koveto create koze (ugyanaz a kulcs):")
    print(f"    median={delta_s.median():,.1f} s   "
          f"P10={delta_s.quantile(0.1):,.1f} s   P90={delta_s.quantile(0.9):,.1f} s")
    print(f"    3500-3700 s koze esik:        {within_1h * 100:.1f}%")
    top2 = counts.head(2).sum() / len(sess)
    print(f"  a ket leggyakoribb minta lefedese: {top2 * 100:.1f}%")
    print("\n  Ertelmezes: az ora pontossagu ujraindulas es a ket mintazatra")
    print("  koncentralodo szekvencia szabalyos, ismetlodo forgalomra utal.")
    print("  Ezt a meresi kornyezet leirasaba kell irni, es gyengiti a")
    print("  degradacio-hipotezist (2. fazis): a munkamenetek nem 'elnek'")
    print("  eleg hosszan ahhoz, hogy allapot halmozodjon fel bennuk.")

    sub("A tranzakciok tomege hol van?")
    by_len = sess.assign(bucket=pd.cut(sess["session_length"],
                                       [0, 10, 100, np.inf],
                                       labels=["<=10", "11-100", "100+"]))
    agg = by_len.groupby("bucket", observed=False).agg(
        munkamenet=("session_length", "size"),
        tranzakcio=("session_length", "sum"))
    agg["tranzakcio_%"] = (agg["tranzakcio"] / agg["tranzakcio"].sum() * 100).round(1)
    print(agg.to_string())
    print("\n  FIGYELEM: a munkamenetek tobbsege 8 tranzakcios, de a tranzakciok")
    print("  tobbsege nehany oriasi munkamenetben van. Minden ezt koveto")
    print("  elemzesben meg kell adni, hogy munkamenetre vagy tranzakciora")
    print("  sulyozunk-e.")


# --------------------------------------------------------------------------
# 1.3  Fazisonkenti RTT-profil
# --------------------------------------------------------------------------

def rtt_profile(tx: pd.DataFrame, plot: bool = True) -> None:
    header("1.3  FAZISONKENTI RTT-PROFIL")
    s = tx[tx["session_key"].notna()].copy()

    sub("RTT muvelettipusonkent")
    g = s.groupby("op", observed=True)["rtt_ms"]
    tab = pd.DataFrame({
        "n": g.size(),
        "median": g.median().round(2),
        "IQR": (g.quantile(0.75) - g.quantile(0.25)).round(2),
        "P90": g.quantile(0.9).round(2),
        "P99": g.quantile(0.99).round(2),
        "max": g.max().round(1),
    }).sort_values("n", ascending=False)
    print(tab.to_string())

    sub("RTT vs. seq_in_session (muvelettipuson belul)")
    s["pos_bucket"] = pd.cut(s["seq_in_session"], POSITION_BUCKETS,
                             labels=POSITION_LABELS)
    for op in ["modify", "n1n2", "notify"]:
        part = s[s["op"] == op]
        if part.empty:
            continue
        piv = part.groupby("pos_bucket", observed=False)["rtt_ms"].agg(
            n="size", median="median",
            q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75))
        print(f"\n  op = {op}")
        print(piv.round(2).to_string())

    sub("RTT vs. seq_reverse (a lezaras koreli tranzakciok)")
    s["rev_bucket"] = pd.cut(s["seq_reverse"], POSITION_BUCKETS,
                             labels=POSITION_LABELS)
    for op in ["modify", "n1n2"]:
        part = s[s["op"] == op]
        if part.empty:
            continue
        piv = part.groupby("rev_bucket", observed=False)["rtt_ms"].agg(
            n="size", median="median",
            q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75))
        print(f"\n  op = {op}   (1 = a munkamenet utolso tranzakcioja)")
        print(piv.round(2).to_string())

    if plot:
        _profile_figures(s)


def _profile_figures(s: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ops = s["op"].value_counts()
    ops = [o for o in ops.index if ops[o] >= 50]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    data = [s.loc[s["op"] == o, "rtt_ms"].dropna().values for o in ops]
    axes[0].boxplot(data, labels=ops, showfliers=False)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("RTT (ms, log)")
    axes[0].set_title("RTT muvelettipusonkent")
    axes[0].tick_params(axis="x", rotation=30)

    mod = s[s["op"] == "modify"]
    med = mod.groupby("seq_in_session", observed=True)["rtt_ms"].agg(["median", "size"])
    med = med[med["size"] >= 30].head(40)
    axes[1].plot(med.index, med["median"], "o-", color="#1f4e79")
    axes[1].set_xlabel("seq_in_session")
    axes[1].set_ylabel("median RTT (ms)")
    axes[1].set_title("modify: median RTT a munkameneten beluli pozicio szerint\n"
                      "(csak >= 30 mintas poziciok)")
    fig.suptitle("1.3  Fazisonkenti RTT-profil", fontsize=12)
    savefig(fig, "02_rtt_profil.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    sequence_patterns(sess)
    rtt_profile(tx, plot=not args.no_plot)


if __name__ == "__main__":
    main()
