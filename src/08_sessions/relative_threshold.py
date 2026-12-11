"""
6. fazis: relativ kuszoboles -- ez koti vissza a munkamenet-elemzest a fo
kutatasi kerdeshez.

Az onlab 1.1 fejezete szerint a globalis kuszob nem veszi eszre a gyors
folyamatok relativ lassulasat ("latens hibak"). A munkamenet-kontextus erre
ad megoldast.

  6.1  kuszob_abszolut:  rtt > Q3 + 1.5*IQR (csoport)
       kuszob_relativ:   rtt > k * median(rtt, ugyanaz a munkamenet, azonos tipus)
       A `k` szorzot ugy kalibraljuk, hogy a teljes riasztasi arany megegyezzen
       az abszolut kuszobevel -- igy tisztesseges az osszehasonlitas.
  6.2  Feltetelek: leave-one-out referencia-median, es hierarchikus zsugoritas
       a csoportszintu median fele, ha keves az azonos tipusu tranzakcio.
  6.3  Osszehasonlitas: csak abszolut / csak relativ / VAGY / ES.

A 4. fazis diagnosztikaja miatt egy tovabbi abszolut valtozat is bekerul a
tablaba: a FAZIS-TUDATOS csoportkuszob (path + muvelet + metodus + munkamenet-
fazis). Ez az egyik fo eredmeny: a hamis riasztasok nagy resze nem statisztikai
zaj, hanem hianyzo szegmentalas.

Hasznalat:
    python src/08_sessions/relative_threshold.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import ensure_dirs, header, load_built, savefig, sub

# hierarchikus zsugoritas sulya: ennyi "virtualis" csoportszintu megfigyeles
SHRINK_W = 5.0
# ennel nagyobb csoportnal a leave-one-out median gyakorlatilag a median
LOO_EXACT_MAX = 500
# ennel kevesebb azonos tipusu tranzakcional a referencia teljesen a csoportbol jon
MIN_SAME_TYPE = 5

GROUP_ABS = ["path", "op", "method"]
GROUP_PHASE = ["path", "op", "method", "session_phase"]


# --------------------------------------------------------------------------
# Segedek
# --------------------------------------------------------------------------

def loo_median(values: np.ndarray) -> np.ndarray:
    """Leave-one-out median: minden elemre a TOBBI elem medianja."""
    n = len(values)
    if n == 1:
        return np.array([np.nan])
    if n > LOO_EXACT_MAX:
        return np.full(n, float(np.median(values)))
    order = np.argsort(values, kind="stable")
    v = values[order]
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    m = n - 1
    if m % 2 == 1:
        # a maradek median-indexe k1; ha az elhagyott elem elotte volt, csuszik
        k1 = (m - 1) // 2
        out_sorted = np.where(np.arange(n) <= k1, v[k1 + 1], v[k1])
    else:
        a = m // 2 - 1
        b = m // 2
        lo = np.where(np.arange(n) <= a, v[a + 1], v[a])
        hi = np.where(np.arange(n) <= b, v[b + 1], v[b])
        out_sorted = (lo + hi) / 2.0
    out = out_sorted[ranks]
    return out


def iqr_threshold(series: pd.Series, k: float = 1.5) -> float:
    q1, q3 = series.quantile([0.25, 0.75])
    return float(q3 + k * (q3 - q1))


def group_flags(tx: pd.DataFrame, cols: list[str], min_group: int = 30,
                k: float = 1.5) -> pd.Series:
    """Csoportszintu IQR kuszob; kis csoport a globalisra esik vissza."""
    grp = tx.groupby(cols, dropna=False, observed=True)["rtt_ms"]
    q1 = grp.transform(lambda s: s.quantile(0.25))
    q3 = grp.transform(lambda s: s.quantile(0.75))
    n = grp.transform("size")
    thr = q3 + k * (q3 - q1)
    thr = thr.where(n >= min_group, iqr_threshold(tx["rtt_ms"], k))
    return tx["rtt_ms"] > thr


# --------------------------------------------------------------------------
# 6.1-6.2  Relativ kuszob
# --------------------------------------------------------------------------

def relative_score(tx: pd.DataFrame) -> pd.DataFrame:
    """rtt / referencia-median, leave-one-out + hierarchikus zsugoritassal."""
    s = tx[tx["session_key"].notna()].copy()

    # csoportszintu (fazis-tudatos) median -- ez a zsugoritas celpontja
    s["group_median"] = s.groupby(GROUP_PHASE, dropna=False,
                                  observed=True)["rtt_ms"].transform("median")

    key = ["session_key", "op"]
    grp = s.groupby(key, dropna=False, observed=True)["rtt_ms"]
    s["same_type_n"] = grp.transform("size")
    s["loo_median"] = grp.transform(lambda v: pd.Series(
        loo_median(v.to_numpy(dtype=float)), index=v.index))

    n_eff = (s["same_type_n"] - 1).clip(lower=0)
    ref = ((n_eff * s["loo_median"].fillna(s["group_median"])
            + SHRINK_W * s["group_median"]) / (n_eff + SHRINK_W))
    s["ref_median"] = ref
    s["rel_score"] = s["rtt_ms"] / s["ref_median"]
    s["has_own_reference"] = s["same_type_n"] >= MIN_SAME_TYPE
    return s


def calibrate_k(rel_score: pd.Series, target_rate: float) -> float:
    """A k szorzo ugy, hogy a riasztasi arany a celertek legyen."""
    return float(rel_score.quantile(1 - target_rate))


# --------------------------------------------------------------------------
# 6.3  Osszehasonlitas
# --------------------------------------------------------------------------

def compare_methods(s: pd.DataFrame, days: float) -> pd.DataFrame:
    abs_group = group_flags(s, GROUP_ABS)
    abs_phase = group_flags(s, GROUP_PHASE)
    abs_global = s["rtt_ms"] > iqr_threshold(s["rtt_ms"])

    target = float(abs_group.mean())
    k = calibrate_k(s["rel_score"], target)
    rel = s["rel_score"] > k
    print(f"  kalibralt k szorzo:             {k:.2f}  "
          f"(cel riasztasi arany = {target * 100:.2f}%, a csoportos IQR-e)")

    methods = {
        "M1 globalis IQR": abs_global,
        "M2 csoportos IQR": abs_group,
        "M3 csoport + fazis IQR": abs_phase,
        "M4 relativ (munkamenet)": rel,
        "M5 M2 VAGY M4": abs_group | rel,
        "M6 M2 ES M4": abs_group & rel,
        "M7 M3 VAGY M4": abs_phase | rel,
        "M8 M3 ES M4": abs_phase & rel,
    }

    status = s["status_code"].astype(str)
    independent = (status.isin(["500", "409", "408", "504"]) | ~s["has_response"])

    rows = []
    for name, flag in methods.items():
        n = int(flag.sum())
        sess_hit = s.loc[flag, "session_key"].nunique()
        rows.append({
            "modszer": name,
            "riasztas": n,
            "riasztas %": round(flag.mean() * 100, 2),
            "riasztas/nap": round(n / days, 1),
            "erintett munkamenet": sess_hit,
            "setup-fazisu %": round(
                (s.loc[flag, "session_phase"] == "setup").mean() * 100, 1),
            "fuggetlen jelet fed": int((flag & independent).sum()),
            "fuggetlen jel recall %": round(
                (flag & independent).sum() / independent.sum() * 100, 1),
        })
    return pd.DataFrame(rows), methods, k


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    days = (tx["start_time"].max() - tx["start_time"].min()).total_seconds() / 86400

    header("6.1-6.2  RELATIV KUSZOB ELOALLITASA")
    s = relative_score(tx)
    print(f"  tranzakcio munkamenet-kulccsal: {len(s):,}")
    print(f"  sajat referenciaval (>= {MIN_SAME_TYPE} azonos tipusu): "
          f"{int(s['has_own_reference'].sum()):,} "
          f"({s['has_own_reference'].mean() * 100:.1f}%)")
    print(f"  zsugoritas sulya (w):           {SHRINK_W:g} virtualis megfigyeles")
    sub("A referencia-median forrasa munkamenethossz szerint")
    bucket = pd.cut(s["same_type_n"], [0, 1, 2, 4, 9, np.inf],
                    labels=["1", "2", "3-4", "5-9", "10+"])
    print(s.groupby(bucket, observed=False).agg(
        tranzakcio=("rtt_ms", "size"),
        sajat_suly=("same_type_n", lambda x: round(
            float(((x - 1) / (x - 1 + SHRINK_W)).mean()), 3))).to_string())

    header("6.3  A NEGY (+ NEGY) MODSZER OSSZEHASONLITASA")
    table, methods, k = compare_methods(s, days)
    print()
    print(table.to_string(index=False))

    sub("Mit fog meg a relativ kuszob, amit az abszolut nem?")
    only_rel = methods["M4 relativ (munkamenet)"] & ~methods["M2 csoportos IQR"]
    only_abs = methods["M2 csoportos IQR"] & ~methods["M4 relativ (munkamenet)"]
    print(f"  csak a relativ jeloli:          {int(only_rel.sum()):,}")
    print(f"    ezek median RTT-je:           {s.loc[only_rel, 'rtt_ms'].median():.2f} ms")
    print(f"    a csoportkuszob alatt:        "
          f"{s.loc[only_rel, 'rtt_ms'].median() / s['rtt_ms'].median():.1f}x a globalis median")
    print(f"  csak az abszolut jeloli:        {int(only_abs.sum()):,}")
    print(f"    ezek median RTT-je:           {s.loc[only_abs, 'rtt_ms'].median():.2f} ms")
    print(f"    ebbol setup-fazisu:           "
          f"{(s.loc[only_abs, 'session_phase'] == 'setup').mean() * 100:.1f}%")
    print("\n  Ez a 'latens hiba' definicioja: a relativ kuszob olyan")
    print("  tranzakciokat emel ki, amelyek abszolut ertekben gyorsak, de a")
    print("  sajat munkamenetukhoz kepest kiugroak.")

    sub("Muveletenkenti bontas -- hol ter el a ket szemlelet")
    per_op = pd.DataFrame({
        "n": s.groupby("op", observed=True).size(),
        "M2 abszolut": s.groupby("op", observed=True).apply(
            lambda d: int(methods["M2 csoportos IQR"].loc[d.index].sum()),
            include_groups=False),
        "M4 relativ": s.groupby("op", observed=True).apply(
            lambda d: int(methods["M4 relativ (munkamenet)"].loc[d.index].sum()),
            include_groups=False),
    })
    print(per_op.to_string())

    if not args.no_plot:
        _figure(s, methods, k)

    header("ERTELMEZES")
    print("""  1. A fazis-tudatos abszolut kuszob (M3) ugyanannal a modszertannal
     dolgozik, mint a csoportos (M2), csak a csoportdefinicio bovul a
     munkamenet-fazissal. Ez onmagaban megszunteti a rendszeres, minden
     munkamenetben ismetlodo hamis riasztast.

  2. A relativ kuszob (M4) mas tipusu hibat fog meg: az abszolut ertekben
     gyors, de a sajat munkamenethez kepest lassu tranzakciokat.

  3. A ket szemlelet metszete (M6/M8) keves, de nagyon valoszinuen valodi
     riasztast ad; az uniojuk (M5/M7) a legszelesebb lefedettseget.

  A vegso rangsort a 7. fazis (evaluation.py) adja, injektalt hibakon mert
  precision / recall / F1 alapjan -- a fenti tabla riasztasi terhelest es
  fuggetlen jelekkel valo egybeeset mutat, nem teljesitmenyt.""")


def _figure(s: pd.DataFrame, methods: dict, k: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    score = s["rel_score"].replace([np.inf, -np.inf], np.nan).dropna()
    score = score[score > 0]
    axes[0].hist(np.log10(score), bins=120, color="#b9c6d6")
    axes[0].axvline(np.log10(k), color="#c62828", lw=2,
                    label=f"kalibralt k = {k:.2f}")
    axes[0].set_xlabel("rtt / munkamenet-referencia (log10)")
    axes[0].set_ylabel("tranzakcio")
    axes[0].set_title("Relativ pontszam eloszlasa")
    axes[0].legend(fontsize=8)

    only_rel = methods["M4 relativ (munkamenet)"] & ~methods["M2 csoportos IQR"]
    only_abs = methods["M2 csoportos IQR"] & ~methods["M4 relativ (munkamenet)"]
    both = methods["M2 csoportos IQR"] & methods["M4 relativ (munkamenet)"]
    groups = [s.loc[only_abs, "rtt_ms"], s.loc[both, "rtt_ms"], s.loc[only_rel, "rtt_ms"]]
    axes[1].boxplot([g.dropna().values for g in groups], showfliers=False,
                    labels=["csak abszolut", "mindketto", "csak relativ"])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("RTT (ms, log)")
    axes[1].set_title("A megjelolt tranzakciok RTT-je modszerenkent")
    fig.suptitle("6. fazis  Abszolut vs. relativ kuszoboles", fontsize=12)
    savefig(fig, "06_relativ_kuszob.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
