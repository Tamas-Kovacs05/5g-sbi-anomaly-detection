"""
2. fazis: munkameneten beluli degradacio.

Hipotezis (spec 2): a munkameneten belul a kesobbi tranzakciok lassabbak, mert
az SMF-ben felhalmozodo allapot egyre dragabb kezelni.

  2.1  Alapvizsgalat: RTT vs. seq_in_session azonos muvelettipuson belul,
       Spearman-korrelacio, pozicio-bucketek.
  2.2  KOTELEZO kontroll: survivorship bias -- retegzett elemzes azonos
       hosszusagu munkameneteken.
  2.3  Onkontrollos vizsgalat: rtt_relative = rtt / median(azonos munkamenet,
       azonos tipus), leave-one-out. Ez keruli meg a 19 IMSI problemajat.
  2.4  Vegyes hatasu modell (csak ha a 2.3 pozitiv).

HARMADIK KONTROLL, amit ez az adathalmaz kikenyszerit: a munkamenet-FAZIS.
Az 1.2 szerint a munkamenetek tobbsege ugyanazt a
create -> setup -> (1 ora szunet) -> teardown mintat koveti. Emiatt a
`seq_in_session` szinte determinisztikusan meghatarozza a fazist, a fazis
pedig az RTT-t (setup modify ~88 ms, teardown modify ~1.4 ms). Fazis-kontroll
nelkul a "degradacio" barmilyen iranyu eredmenye artefaktum.

Hasznalat:
    python src/08_sessions/degradation.py
    python src/08_sessions/degradation.py --mixed          # 2.4 vegyes modell
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import bootstrap_ci, ensure_dirs, header, load_built, savefig, sub
from relative_threshold import loo_median

MIN_SAME_TYPE = 5
POSITION_BUCKETS = [0, 1, 3, 6, 10, np.inf]
POSITION_LABELS = ["1", "2-3", "4-6", "7-10", "11+"]


def _spearman(x: pd.Series, y: pd.Series, label: str) -> None:
    ok = x.notna() & y.notna()
    if ok.sum() < 10:
        print(f"  {label}: tul keves minta ({int(ok.sum())})")
        return
    rho, p = spearmanr(x[ok], y[ok])
    print(f"  {label}: rho={rho:+.4f}  p={p:.3g}  n={int(ok.sum()):,}")


# --------------------------------------------------------------------------
# 2.1  Alapvizsgalat
# --------------------------------------------------------------------------

def basic(s: pd.DataFrame, op: str = "modify") -> None:
    header(f"2.1  ALAPVIZSGALAT (op = {op})")
    part = s[s["op"] == op].copy()
    print(f"  tranzakcio:                     {len(part):,}")

    _spearman(part["seq_in_session"], part["rtt_ms"], "RTT vs. seq_in_session")

    sub("Pozicio-bucketek (median + IQR)")
    part["bucket"] = pd.cut(part["seq_in_session"], POSITION_BUCKETS,
                            labels=POSITION_LABELS)
    tab = part.groupby("bucket", observed=False)["rtt_ms"].agg(
        n="size", median="median",
        q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75))
    print(tab.round(2).to_string())

    sub("Ugyanez FAZISONKENT bontva")
    tab2 = part.groupby(["session_phase", "bucket"], observed=False)["rtt_ms"].agg(
        n="size", median="median")
    print(tab2.round(2).to_string())
    print("\n  A bucketek kozotti kulonbseg nagyobb reszt a fazis-osszetetel")
    print("  valtozasa okozza, nem a pozicio maga.")

    sub("Csak a steady fazis (fazis-kontroll)")
    steady = part[part["session_phase"] == "steady"]
    _spearman(steady["seq_in_session"], steady["rtt_ms"],
              "RTT vs. seq_in_session (steady)")
    print(f"  n = {len(steady):,}")


# --------------------------------------------------------------------------
# 2.2  Survivorship bias -- retegzett elemzes
# --------------------------------------------------------------------------

def stratified(s: pd.DataFrame, op: str = "modify", min_sessions: int = 20,
               plot: bool = True) -> pd.DataFrame:
    header("2.2  SURVIVORSHIP BIAS -- RETEGZETT ELEMZES")
    print("  Csak azonos hosszusagu munkameneteket hasonlitunk ossze: a magas")
    print("  sorszamoknal kulonben csak a 'tulelo' munkamenetek szerepelnek.")

    part = s[s["op"] == op]
    rows = []
    for length, grp in part.groupby("session_length", observed=True):
        n_sess = grp["session_key"].nunique()
        if n_sess < min_sessions or length > 20:
            continue
        med = grp.groupby("seq_in_session", observed=True)["rtt_ms"].median()
        if len(med) < 3:
            continue
        rho, p = spearmanr(med.index, med.values)
        rows.append({"session_length": int(length), "munkamenet": n_sess,
                     "poziciok": len(med), "rho(median)": round(float(rho), 3),
                     "p": round(float(p), 4),
                     "elso_median": round(float(med.iloc[0]), 2),
                     "utolso_median": round(float(med.iloc[-1]), 2)})
    table = pd.DataFrame(rows)
    sub("Retegenkent (csak >= 20 munkamenetes retegek, hossz <= 20)")
    if table.empty:
        print("  Nincs eleg nagy reteg.")
        return table
    print(table.to_string(index=False))

    pos = int((table["rho(median)"] > 0).sum())
    print(f"\n  a retegek {pos}/{len(table)}-ban NOVEKVO a trend")
    print("  Ha csak az osszevont adaton lenne trend, de a retegekben nem:")
    print("  szelekcios artefaktum. Itt a retegek is a fazis-mintat kovetik,")
    print("  ezert a retegzes onmagaban nem elegendo kontroll -- lasd 2.3.")

    if plot and len(table):
        _strat_figure(part, table)
    return table


def _strat_figure(part: pd.DataFrame, table: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for length in table["session_length"]:
        grp = part[part["session_length"] == length]
        med = grp.groupby("seq_in_session", observed=True)["rtt_ms"].median()
        ax.plot(med.index, med.values, "o-", lw=1.2, ms=3.5,
                label=f"hossz={length} (n={grp['session_key'].nunique()})")
    ax.set_yscale("log")
    ax.set_xlabel("seq_in_session")
    ax.set_ylabel("median RTT (ms, log)")
    ax.set_title("2.2  Retegzett elemzes: median RTT pozicionkent, "
                 "munkamenethossz szerint")
    ax.legend(fontsize=7, ncol=2)
    savefig(fig, "03_degradacio_retegzett.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2.3  Onkontrollos vizsgalat
# --------------------------------------------------------------------------

def self_controlled(s: pd.DataFrame, op: str = "modify") -> pd.DataFrame:
    header("2.3  ONKONTROLLOS VIZSGALAT")
    print("  rtt_relative = rtt / median(azonos munkamenet, azonos tipus),")
    print(f"  leave-one-out, csak >= {MIN_SAME_TYPE} azonos tipusu tranzakcio eseten.")

    part = s[s["op"] == op].copy()
    grp = part.groupby("session_key", observed=True)["rtt_ms"]
    part["same_type_n"] = grp.transform("size")
    part["loo_median"] = grp.transform(lambda v: pd.Series(
        loo_median(v.to_numpy(dtype=float)), index=v.index))
    part = part[part["same_type_n"] >= MIN_SAME_TYPE].copy()
    part["rtt_relative"] = part["rtt_ms"] / part["loo_median"]

    print(f"\n  vizsgalhato tranzakcio:         {len(part):,}")
    print(f"  vizsgalhato munkamenet:         {part['session_key'].nunique():,}")
    if part.empty:
        return part

    _spearman(part["seq_in_session"], part["rtt_relative"],
              "rtt_relative vs. seq_in_session")

    sub("Normalizalt RTT pozicio-bucketenkent")
    part["bucket"] = pd.cut(part["seq_in_session"], POSITION_BUCKETS,
                            labels=POSITION_LABELS)
    print(part.groupby("bucket", observed=False)["rtt_relative"].agg(
        n="size", median="median",
        q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)).round(3).to_string())

    sub("Fazis-kontrollal: csak steady")
    steady = part[part["session_phase"] == "steady"]
    if len(steady) > 100:
        _spearman(steady["seq_in_session"], steady["rtt_relative"],
                  "rtt_relative vs. seq_in_session (steady)")
        # relativ pozicio a munkameneten belul: 0..1, hosszfuggetlen
        steady = steady.copy()
        steady["rel_pos"] = steady["seq_in_session"] / steady["session_length"]
        _spearman(steady["rel_pos"], steady["rtt_relative"],
                  "rtt_relative vs. relativ pozicio (0-1)")
        decile = pd.qcut(steady["rel_pos"], 10, duplicates="drop")
        tab = steady.groupby(decile, observed=False)["rtt_relative"].agg(
            n="size", median="median")
        print("\n  Relativ pozicio decilisek:")
        print(tab.round(3).to_string())
        first = tab["median"].iloc[0]
        last = tab["median"].iloc[-1]
        print(f"\n  utolso / elso decilis median aranya: {last / first:.3f}  "
              f"({(last / first - 1) * 100:+.1f}%)")
        lo, hi = bootstrap_ci(steady.loc[decile == decile.cat.categories[-1],
                                         "rtt_relative"].values)
        print(f"  az utolso decilis medianjanak 95% CI-je: [{lo:.3f}, {hi:.3f}]")
    return part


# --------------------------------------------------------------------------
# 2.4  Vegyes hatasu modell
# --------------------------------------------------------------------------

def mixed_model(part: pd.DataFrame, max_rows: int = 20000,
                seed: int = 42) -> None:
    header("2.4  VEGYES HATASU MODELL")
    import statsmodels.formula.api as smf

    d = part[part["session_phase"] == "steady"].copy()
    d = d[(d["rtt_ms"] > 0) & d["seq_in_session"].notna()]
    d["log_rtt"] = np.log(d["rtt_ms"])
    d["pos"] = d["seq_in_session"]
    d["pod"] = d["req_pod"].astype(str)
    d["rs"] = d["replicaset"].astype(str)
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=seed)
    print(f"  minta:                          {len(d):,} tranzakcio, "
          f"{d['session_key'].nunique()} munkamenet, {d['pod'].nunique()} pod")

    model = smf.mixedlm("log_rtt ~ pos", d, groups=d["session_key"],
                        vc_formula={"pod": "0 + C(pod)"})
    res = model.fit(method="lbfgs", maxiter=200)
    print(res.summary().as_text())

    coef = res.params.get("pos", np.nan)
    ci = res.conf_int().loc["pos"] if "pos" in res.params.index else None
    if ci is not None:
        print(f"\n  pos egyutthato:  {coef:+.6f}  95% CI "
              f"[{ci[0]:+.6f}, {ci[1]:+.6f}]  (log-skalan)")
        for step in (9, 99):
            eff = (np.exp(coef * step) - 1) * 100
            lo = (np.exp(ci[0] * step) - 1) * 100
            hi = (np.exp(ci[1] * step) - 1) * 100
            print(f"    +{step} pozicioval: {eff:+.2f}%  CI [{lo:+.2f}%, {hi:+.2f}%]")
        print("\n  A hatasmeret szamit, nem a p-ertek: ekkora mintan barmi")
        print("  szignifikans lesz.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", default="modify")
    ap.add_argument("--mixed", action="store_true", help="2.4 vegyes modell futtatasa")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    s = tx[tx["session_key"].notna()].copy()

    basic(s, args.op)
    stratified(s, args.op, plot=not args.no_plot)
    part = self_controlled(s, args.op)
    if args.mixed and len(part) > 100:
        mixed_model(part)
    elif not args.mixed:
        print("\n  (A 2.4 vegyes modell kulon kapcsoloval fut: --mixed)")


if __name__ == "__main__":
    main()
