"""
4. fazis: munkamenet-szintu anomalia-aggregacio.

Hipotezis (spec 4): ha egy munkameneten belul tobb tranzakcio is anomalis, az
valoszinubben valodi problema, mint szorvanyos egyedi kiugrasok.

  4.1  Az anomaliak eloszlasa a munkamenetek kozott, osszevetve a
       null-hipotezissel (veletlen szorodas). A null-modellt permutacioval
       allitjuk elo, mert a munkamenethosszok eloszlasa extrem ferde -- egy
       zart alaku binomialis kozelites itt felrevezetne.
  4.2  Riasztasi szabalyok (S1-S4) es a riasztasi terheles osszevetese.
  4.3  Validacio fuggetlen jelekkel (500, 409, csonka/timeout, rollout).

Hasznalat:
    python src/08_sessions/aggregation.py
    python src/08_sessions/aggregation.py --iterations 5000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import ensure_dirs, header, load_built, savefig, sub

ROLLOUT_START = pd.Timestamp("2025-08-06")
ROLLOUT_END = pd.Timestamp("2025-08-12")

# S3 kuszob: a munkameneten beluli anomalia-arany
S3_RATIO = 0.30


# --------------------------------------------------------------------------
# 4.1  Eloszlas es null-hipotezis
# --------------------------------------------------------------------------

def anomaly_distribution(tx: pd.DataFrame, sess: pd.DataFrame,
                         iterations: int, seed: int = 42,
                         plot: bool = True) -> None:
    header("4.1  ANOMALIA-ELOSZLAS A MUNKAMENETEK KOZOTT")
    s = tx[tx["session_key"].notna()]
    p = float(s["is_anomaly_abs"].mean())
    print(f"  csoportos IQR kuszobbel jelolt anomalia: "
          f"{int(s['is_anomaly_abs'].sum()):,} / {len(s):,} ({p * 100:.2f}%)")

    obs = sess["n_anomaly_abs"]
    sub("Megfigyelt eloszlas")
    tab = pd.cut(obs, [-0.5, 0.5, 1.5, 2.5, np.inf],
                 labels=["0", "1", "2", "3+"]).value_counts().sort_index()
    tab = tab.rename("munkamenet").to_frame()
    tab["%"] = (tab["munkamenet"] / len(sess) * 100).round(2)
    print(tab.to_string())

    sub(f"Null-modell: permutacio ({iterations:,} iteracio)")
    lengths = sess["session_length"].values
    n_tx = int(lengths.sum())
    n_anom = int(s["is_anomaly_abs"].sum())
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    rng = np.random.default_rng(seed)

    stats = {"ge2": [], "ge3": [], "max": [], "var": []}
    for _ in range(iterations):
        hits = rng.choice(n_tx, size=n_anom, replace=False)
        counts = np.histogram(hits, bins=bounds)[0]
        stats["ge2"].append(int((counts >= 2).sum()))
        stats["ge3"].append(int((counts >= 3).sum()))
        stats["max"].append(int(counts.max()))
        stats["var"].append(float(counts.var()))

    rows = []
    for name, observed in [("munkamenet >= 2 anomaliaval", int((obs >= 2).sum())),
                           ("munkamenet >= 3 anomaliaval", int((obs >= 3).sum())),
                           ("max anomalia egy munkamenetben", int(obs.max())),
                           ("anomalia-szam varianciaja", float(obs.var()))]:
        key = {"munkamenet >= 2 anomaliaval": "ge2",
               "munkamenet >= 3 anomaliaval": "ge3",
               "max anomalia egy munkamenetben": "max",
               "anomalia-szam varianciaja": "var"}[name]
        null = np.array(stats[key], dtype=float)
        p_val = float((null >= observed).mean())
        rows.append({"metrika": name, "megfigyelt": round(observed, 2),
                     "null_median": round(float(np.median(null)), 2),
                     "null_P95": round(float(np.quantile(null, 0.95)), 2),
                     "p(null >= megfigyelt)": p_val})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n  Ertelmezes -- a ket ellentetes iranyu jel egyutt olvasando:")
    print("    (1) A >= 2 es >= 3 anomaliat tartalmazo munkamenetek szama")
    print("        szignifikansan MAGASABB a veletlennel: az anomaliak valoban")
    print("        klaszterezodnek. Ez tamasztja ala a 4.2 szabalyokat.")
    print("    (2) A maximum es a variancia viszont ALACSONYABB a nullnal, mert")
    print("        a permutacio a hosszal aranyosan szorja szet az anomaliakat,")
    print("        es a nehany oriasi munkamenet a meretehez kepest KEVESEBB")
    print("        anomaliat tartalmaz. Ezert a var/mean szorodasi index itt")
    print("        felrevezeto -- a >= 2 / >= 3 szamlalo a valos teszt.")

    sub("Fontos korrekcio: a hosszeloszlas hatasa")
    print("  A permutacios null-modell megorzi a munkamenethosszokat, tehat a")
    print("  tulszorodas NEM abbol jon, hogy nehany munkamenet oriasi. Ha")
    print("  megis csak a tipikus (<= 10 tranzakcios) munkameneteket nezzuk:")
    small = sess[sess["session_length"] <= 10]
    print(f"    munkamenet:                   {len(small):,}")
    print(f"    ebbol >= 1 anomalia:          {int((small['n_anomaly_abs'] >= 1).sum()):,}")
    print(f"    ebbol >= 2 anomalia:          {int((small['n_anomaly_abs'] >= 2).sum()):,}")
    print(f"    atlagos anomalia/munkamenet:  {small['n_anomaly_abs'].mean():.3f}")

    if plot:
        _dist_figure(obs, np.array(stats["ge2"]), int((obs >= 2).sum()))


def _dist_figure(obs: pd.Series, null_ge2: np.ndarray, observed_ge2: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    counts = obs.clip(upper=10).value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color="#1f4e79")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("anomalia / munkamenet (10+ osszevonva)")
    axes[0].set_ylabel("munkamenet (log)")
    axes[0].set_title("Megfigyelt anomalia-eloszlas")

    axes[1].hist(null_ge2, bins=40, color="#b9c6d6", label="null (permutacio)")
    axes[1].axvline(observed_ge2, color="#c62828", lw=2.4,
                    label=f"megfigyelt = {observed_ge2}")
    axes[1].set_xlabel("munkamenet >= 2 anomaliaval")
    axes[1].set_ylabel("iteracio")
    axes[1].set_title("Null-hipotezis vs. megfigyeles")
    axes[1].legend(fontsize=8)
    fig.suptitle("4.1  Az anomaliak klaszterezodese munkamenetekben", fontsize=12)
    savefig(fig, "04_anomalia_aggregacio.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 4.2  Riasztasi szabalyok
# --------------------------------------------------------------------------

def alert_rules(tx: pd.DataFrame, sess: pd.DataFrame) -> pd.DataFrame:
    """S1-S4: mely munkamenetekre menne riasztas."""
    s = tx[tx["session_key"].notna()].sort_values("start_time")

    # S4: legalabb 2 anomalia egymast koveto tranzakciokon
    a = s.groupby("session_key", observed=True)["is_anomaly_abs"]
    consecutive = (s["is_anomaly_abs"] & a.shift(1).fillna(False)).groupby(
        s["session_key"], observed=True).max()

    rules = pd.DataFrame(index=sess.index)
    rules["S1"] = sess["n_anomaly_abs"] >= 1
    rules["S2"] = sess["n_anomaly_abs"] >= 2
    rules["S3"] = sess["anomaly_ratio"] > S3_RATIO
    rules["S4"] = consecutive.reindex(sess.index).fillna(False).astype(bool)
    return rules


def rule_report(tx: pd.DataFrame, sess: pd.DataFrame,
                rules: pd.DataFrame) -> None:
    header("4.2  MUNKAMENET-SZINTU RIASZTASI SZABALYOK")
    days = (tx["start_time"].max() - tx["start_time"].min()).total_seconds() / 86400
    n_anom_tx = int(tx["is_anomaly_abs"].sum())

    print(f"  megfigyelesi idoszak:           {days:.1f} nap "
          f"(3 adathezaggal egyutt)")
    print(f"  S1 alapertelmezes: minden anomalis tranzakcio -> "
          f"{n_anom_tx:,} riasztas ({n_anom_tx / days:.0f}/nap)")

    rows = []
    for name in ["S1", "S2", "S3", "S4"]:
        hit = rules[name]
        covered = int(sess.loc[hit, "n_anomaly_abs"].sum())
        rows.append({
            "szabaly": name,
            "riasztott munkamenet": int(hit.sum()),
            "% munkamenet": round(hit.mean() * 100, 2),
            "riasztas/nap": round(hit.sum() / days, 1),
            "lefedett anomalis tx": covered,
            "lefedettseg %": round(covered / n_anom_tx * 100, 1),
        })
    tab = pd.DataFrame(rows)
    print()
    print(tab.to_string(index=False))
    print(f"\n  S3 kuszob: anomalia-arany > {S3_RATIO:.0%}")
    print("\n  A riasztasi terheles onmagaban nem donti el, melyik szabaly jobb;")
    print("  a precision/recall/F1 osszehasonlitas a 7. fazis kereteben, injektalt")
    print("  hibakon tortenik (evaluation.py).")

    sub("DIAGNOSZTIKA: miert riaszt az S1 szinte minden munkamenetre?")
    s2 = tx[(tx["session_key"].notna()) & (tx["session_length"] <= 10)]
    piv = s2.pivot_table(index="op", columns="seq_in_session",
                         values="is_anomaly_abs", aggfunc="mean")
    print("  Anomalia-arany muvelet x munkameneten beluli pozicio szerint")
    print("  (csak <= 10 tranzakcios munkamenetek):")
    print(piv.round(2).to_string())
    mod = s2[s2["op"] == "modify"]
    med = mod.groupby("seq_in_session", observed=True)["rtt_ms"].median()
    thr = float(tx.loc[tx["op"] == "modify", "group_iqr_threshold"].median())
    print(f"\n  A modify csoport IQR-kuszobe:   {thr:.1f} ms")
    print("  A modify median RTT-je pozicionkent:")
    print("    " + "  ".join(f"{int(k)}:{v:.0f}ms" for k, v in med.items()))
    print("\n  Ez a fazis fo negativ eredmenye: a csoportos (path+muvelet+metodus)")
    print("  kuszob NEM ismeri a munkamenet-fazist. A PDU session felepitesehez")
    print("  tartozo modify termeszetes modon ~100 ms, a lebontashoz tartozo")
    print("  ~1-3 ms -- ugyanabban a csoportban. A kuszob a lassabb fazist")
    print("  rendszeresen anomalianak jeloli, ezert riaszt szinte minden")
    print("  munkamenetre. Nem zajos meres, hanem hianyzo szegmentalas.")
    print("  A 6. fazis (relativ kuszob) pontosan erre ad valaszt.")

    sub("Atfedes a szabalyok kozott")
    print(pd.crosstab(rules["S2"], rules["S4"],
                      rownames=["S2 (>=2 anomalia)"],
                      colnames=["S4 (>=2 egymas utan)"]).to_string())


# --------------------------------------------------------------------------
# 4.3  Validacio fuggetlen jelekkel
# --------------------------------------------------------------------------

def external_validation(tx: pd.DataFrame, sess: pd.DataFrame,
                        rules: pd.DataFrame) -> None:
    header("4.3  VALIDACIO FUGGETLEN JELEKKEL")
    s = tx[tx["session_key"].notna()].copy()
    s["status"] = s["status_code"].astype(str)

    signals = {
        "500-as valasz": s["status"] == "500",
        "409-es konfliktus": s["status"] == "409",
        "csonka (nincs valasz)": ~s["has_response"],
        "408/504 timeout": s["status"].isin(["408", "504"]),
    }
    flags = pd.DataFrame(index=sess.index)
    for name, mask in signals.items():
        keys = s.loc[mask, "session_key"].unique()
        flags[name] = sess.index.isin(keys)
    flags["rollout (aug 6-11)"] = ((sess["start_time"] >= ROLLOUT_START)
                                   & (sess["start_time"] < ROLLOUT_END)).values

    rows = []
    for name in flags.columns:
        f = flags[name]
        if f.sum() == 0:
            continue
        for rule in ["S1", "S2", "S4"]:
            base = rules[rule].mean()
            enriched = rules.loc[f, rule].mean()
            rows.append({
                "fuggetlen jel": name,
                "erintett munkamenet": int(f.sum()),
                "szabaly": rule,
                "riasztasi arany a jelnel": round(enriched * 100, 1),
                "alap riasztasi arany": round(base * 100, 1),
                "durvitas (lift)": round(enriched / base, 2) if base else np.nan,
            })
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n  Lift > 1: a szabaly felulreprezentaltan riaszt azokra a")
    print("  munkamenetekre, amelyeket fuggetlen jel is problemasnak mutat.")

    sub("Figyelmeztetes az ertelmezeshez")
    print("  A fuggetlen jelek is a hosszu munkamenetekben surusodnek (a 409-ek")
    print("  8 munkamenetben vannak), es a hosszabb munkamenetben trivialisan")
    print("  nagyobb esely van anomaliara. A lift ezert reszben hossz-hatas.")
    print("  Hosszra kontrollalt valtozat:")
    small = sess["session_length"].between(5, 20)
    for name in flags.columns:
        f = flags[name] & small.values
        if f.sum() < 3:
            continue
        base = rules.loc[small.values, "S2"].mean()
        enriched = rules.loc[f, "S2"].mean()
        print(f"    {name:<24s} n={int(f.sum()):4d}  S2 riasztas: "
              f"{enriched * 100:5.1f}%  (alap {base * 100:.1f}%, "
              f"lift {enriched / base if base else float('nan'):.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    anomaly_distribution(tx, sess, args.iterations, plot=not args.no_plot)
    rules = alert_rules(tx, sess)
    rule_report(tx, sess, rules)
    external_validation(tx, sess, rules)


if __name__ == "__main__":
    main()
