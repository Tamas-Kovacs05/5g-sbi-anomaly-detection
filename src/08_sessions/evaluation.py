"""
7. fazis: kozos kiertekelesi keret -- munkamenet-tudatos szintetikus injektalas.

  7.1  Injektalasi tipusok:
         T1  munkamenet-szintu eltolas   -- egy munkamenet MINDEN tranzakcioja x1.5
         T2  fokozatos degradacio        -- a munkameneten belul linearisan novekvo
         T3  pontszeru, munkameneten belul -- egyetlen tranzakcio x5
         T4  korai jel                   -- csak a create lassu (x3), a tobbi normal
  7.2  Metrikak ket szinten:
         tranzakcio-szint: precision / recall / F1
         munkamenet-szint: megtalalta-e, es hanyadik tranzakcional (detekcios
         keslekedes)
  7.3  Eredmenytabla.

FONTOS: a kuszoboket az INJEKTALT adaton szamoljuk ujra, ahogy egy uzemelo
detektor is tenne. Ami nincs injektalva, azt negativnak tekintjuk -- a
termeszetes kiugrasok igy hamis pozitivkent jelennek meg. Ez nem hiba: pontosan
ezt a hamis riasztasi terhelest akarjuk osszehasonlitani a modszerek kozott.

Hasznalat:
    python src/08_sessions/evaluation.py
    python src/08_sessions/evaluation.py --repeats 5 --n-sessions 60
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import ensure_dirs, header, load_built, savefig, sub
from relative_threshold import (GROUP_ABS, GROUP_PHASE, MIN_SAME_TYPE,
                                SHRINK_W, group_flags, iqr_threshold,
                                loo_median)

# injektalasi parameterek
T1_FACTOR = 1.5
T2_MAX_FACTOR = 2.0
T3_FACTOR = 5.0
T4_FACTOR = 3.0
# T2-nel ettol a szorzotol tekintjuk a tranzakciot valoban erintettnek
T2_MIN_LABEL = 1.2

MIN_LEN, MAX_LEN = 5, 50


# --------------------------------------------------------------------------
# 7.1  Injektalas
# --------------------------------------------------------------------------

def inject(tx: pd.DataFrame, n_sessions: int, rng: np.random.Generator
           ) -> tuple[pd.DataFrame, pd.Series]:
    """Negy injektalasi tipus egy-egy diszjunkt munkamenet-halmazon."""
    s = tx[tx["session_key"].notna()].copy()
    s["rtt_orig"] = s["rtt_ms"]
    s["injected_type"] = None
    s["y_true"] = False

    eligible = s.groupby("session_key", observed=True).agg(
        n=("rtt_ms", "size"),
        gap=("session_gap_affected", "first"),
        has_create=("is_create_ok", "max"))
    eligible = eligible[(eligible["n"].between(MIN_LEN, MAX_LEN)) & (~eligible["gap"])]
    keys = eligible.index.to_numpy()
    rng.shuffle(keys)

    with_create = eligible.loc[eligible["has_create"]].index
    need = min(n_sessions, len(keys) // 4)
    picks = {
        "T1": keys[0:need],
        "T2": keys[need:2 * need],
        "T3": keys[2 * need:3 * need],
        "T4": np.array([k for k in keys[3 * need:] if k in set(with_create)][:need]),
    }

    idx = s.index
    factor = pd.Series(1.0, index=idx)
    label = pd.Series(False, index=idx)
    itype = pd.Series(None, index=idx, dtype="object")

    for name, chosen in picks.items():
        mask = s["session_key"].isin(chosen)
        if not mask.any():
            continue
        if name == "T1":
            factor[mask] = T1_FACTOR
            label[mask] = True
        elif name == "T2":
            pos = s.loc[mask, "seq_in_session"]
            length = s.loc[mask, "session_length"]
            ramp = 1.0 + (T2_MAX_FACTOR - 1.0) * (pos - 1) / (length - 1).clip(lower=1)
            factor[mask] = ramp
            label[mask] = ramp >= T2_MIN_LABEL
        elif name == "T3":
            hit = s[mask].groupby("session_key", observed=True).apply(
                lambda d: d.index[rng.integers(0, len(d))], include_groups=False)
            factor[hit.values] = T3_FACTOR
            label[hit.values] = True
        elif name == "T4":
            hit = s[mask & s["is_create_ok"]].index
            factor[hit] = T4_FACTOR
            label[hit] = True
        itype[mask] = name

    s["rtt_ms"] = s["rtt_orig"] * factor
    s["y_true"] = label
    s["injected_type"] = itype
    s["injected_session"] = s["injected_type"].notna()
    return s, pd.Series({k: len(v) for k, v in picks.items()})


# --------------------------------------------------------------------------
# Detektorok
# --------------------------------------------------------------------------

def relative_flags(s: pd.DataFrame, target_rate: float) -> tuple[pd.Series, float]:
    group_median = s.groupby(GROUP_PHASE, dropna=False,
                             observed=True)["rtt_ms"].transform("median")
    grp = s.groupby(["session_key", "op"], dropna=False, observed=True)["rtt_ms"]
    n = grp.transform("size")
    loo = grp.transform(lambda v: pd.Series(
        loo_median(v.to_numpy(dtype=float)), index=v.index))
    n_eff = (n - 1).clip(lower=0)
    ref = (n_eff * loo.fillna(group_median) + SHRINK_W * group_median) / (n_eff + SHRINK_W)
    score = s["rtt_ms"] / ref
    k = float(score.quantile(1 - target_rate))
    return score > k, k


def detectors(s: pd.DataFrame) -> dict[str, pd.Series]:
    abs_group = group_flags(s, GROUP_ABS)
    abs_phase = group_flags(s, GROUP_PHASE)
    abs_global = s["rtt_ms"] > iqr_threshold(s["rtt_ms"])
    rel, _ = relative_flags(s, float(abs_group.mean()))

    d = {
        "M1 globalis IQR": abs_global,
        "M2 csoportos IQR": abs_group,
        "M3 csoport + fazis": abs_phase,
        "M4 relativ": rel,
        "M5 M2 VAGY M4": abs_group | rel,
        "M6 M2 ES M4": abs_group & rel,
        "M7 M3 VAGY M4": abs_phase | rel,
        "M8 M3 ES M4": abs_phase & rel,
    }
    # munkamenet-szintu megerosites (4.2 S2): >= 2 anomalia a munkamenetben
    for base in ["M2 csoportos IQR", "M3 csoport + fazis", "M7 M3 VAGY M4"]:
        flag = d[base]
        counts = flag.groupby(s["session_key"], observed=True).transform("sum")
        d[f"S2({base.split()[0]})"] = flag & (counts >= 2)
    return d


# --------------------------------------------------------------------------
# 7.2  Metrikak
# --------------------------------------------------------------------------

def score(s: pd.DataFrame, flag: pd.Series, days: float) -> dict:
    y = s["y_true"]
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    # --- munkamenet-szint ---
    # SZIGORU szamitas: egy injektalt munkamenet csak akkor talalat, ha a
    # riasztas tenylegesen egy injektalt tranzakciora esik. Kulonben a
    # termeszetes hamis riasztas "megtalalna" minden munkamenetet, es a
    # munkamenet-szintu recall minden modszerre 1.0 lenne.
    inj_keys = set(s.loc[s["injected_session"], "session_key"].unique())
    alerted = set(s.loc[flag, "session_key"].unique())
    true_hit_keys = set(s.loc[flag & y, "session_key"].unique())
    sess_tp = len(true_hit_keys & inj_keys)
    sess_rec = sess_tp / len(inj_keys) if inj_keys else 0.0
    sess_prec = sess_tp / len(alerted) if alerted else 0.0
    # riasztott injektalt munkamenet, de nem az injektalt tranzakciora
    spurious = len((alerted & inj_keys) - true_hit_keys)

    # detekcios keslekedes: hany tranzakcioval az injektalas kezdete UTAN jelez
    hits = s[flag & y]
    first_alert = hits.groupby("session_key", observed=True)["seq_in_session"].min()
    first_inj = s[y].groupby("session_key", observed=True)["seq_in_session"].min()
    delay = (first_alert - first_inj.reindex(first_alert.index)) + 1
    return {
        "tx_precision": prec, "tx_recall": rec, "tx_F1": f1,
        "riasztas/nap": float(flag.sum()) / days,
        "sess_precision": sess_prec, "sess_recall": sess_rec,
        "vaklarma_munkamenet": float(spurious),
        "detekcios_keslekedes": float(delay.median()) if len(delay) else float("nan"),
    }


def per_type_recall(s: pd.DataFrame, flag: pd.Series) -> dict:
    out = {}
    hit = flag & s["y_true"]
    for name, grp in s[s["injected_session"]].groupby("injected_type", observed=True):
        detected = hit.loc[grp.index].groupby(
            grp["session_key"], observed=True).max()
        out[name] = float(detected.mean())
    return out


def run_once(tx: pd.DataFrame, n_sessions: int, days: float,
             seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    s, picks = inject(tx, n_sessions, rng)
    dets = detectors(s)
    rows = {name: score(s, flag, days) for name, flag in dets.items()}
    types = {name: per_type_recall(s, flag) for name, flag in dets.items()}
    return pd.DataFrame(rows).T, pd.DataFrame(types).T, picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sessions", type=int, default=60,
                    help="injektalt munkamenet tipusonkent")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    days = (tx["start_time"].max() - tx["start_time"].min()).total_seconds() / 86400

    header("7.1  SZINTETIKUS INJEKTALAS")
    print(f"  ismetles:                       {args.repeats}")
    print(f"  injektalt munkamenet / tipus:   {args.n_sessions}")
    print(f"  jelolt munkamenetek hossza:     {MIN_LEN}-{MAX_LEN} tranzakcio, "
          f"hezaggal nem erintett")
    print(f"  T1 eltolas x{T1_FACTOR}   T2 rampa ->x{T2_MAX_FACTOR}   "
          f"T3 pontszeru x{T3_FACTOR}   T4 csak create x{T4_FACTOR}")

    tables, type_tables = [], []
    for i in range(args.repeats):
        table, types, picks = run_once(tx, args.n_sessions, days, args.seed + i)
        tables.append(table)
        type_tables.append(types)
        if i == 0:
            print(f"\n  tenylegesen injektalt munkamenet: {picks.to_dict()}")

    result = sum(tables) / len(tables)
    types = sum(type_tables) / len(type_tables)

    header("7.3  EREDMENYTABLA (atlagolva az ismetlesekre)")
    show = result.copy()
    for c in ["tx_precision", "tx_recall", "tx_F1", "sess_precision", "sess_recall"]:
        show[c] = show[c].round(3)
    show["riasztas/nap"] = show["riasztas/nap"].round(1)
    show["detekcios_keslekedes"] = show["detekcios_keslekedes"].round(1)
    show["vaklarma_munkamenet"] = show["vaklarma_munkamenet"].round(1)
    print(show.to_string())

    sub("Munkamenet-szintu recall injektalasi tipusonkent")
    print(types.round(3).to_string())
    print("\n  T1 = munkamenet-szintu eltolas   T2 = fokozatos degradacio")
    print("  T3 = pontszeru kiugras           T4 = korai jel (csak a create)")
    print("\n  A T4 sor a 3. fazis hipotezisenek kiserleti parja: felismeri-e a")
    print("  rendszer a korai jelet, ha az tenylegesen ott van?")

    best = show["tx_F1"].idxmax()
    sub("Osszegzes")
    print(f"  legjobb tranzakcio-szintu F1:   {best}  "
          f"({show.loc[best, 'tx_F1']:.3f})")
    print(f"  a jelenlegi alapertelmezes:     M2 csoportos IQR  "
          f"({show.loc['M2 csoportos IQR', 'tx_F1']:.3f})")
    print("\n  A riasztas/nap oszlop a teljes terhelest mutatja (injektalt +")
    print("  termeszetes kiugrasok egyutt), tehat kozvetlenul osszevetheto az")
    print("  uzemeltetesi kapacitassal.")

    if not args.no_plot:
        _figure(show)


def _figure(show: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    idx = np.arange(len(show))
    axes[0].barh(idx - 0.2, show["tx_precision"], height=0.4,
                 color="#1f4e79", label="precision")
    axes[0].barh(idx + 0.2, show["tx_recall"], height=0.4,
                 color="#ef6c00", label="recall")
    axes[0].set_yticks(idx)
    axes[0].set_yticklabels(show.index, fontsize=8)
    axes[0].set_xlabel("tranzakcio-szint")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Precision / recall")

    axes[1].scatter(show["riasztas/nap"], show["tx_F1"], s=45, color="#c62828")
    for name, row in show.iterrows():
        axes[1].annotate(name.split()[0], (row["riasztas/nap"], row["tx_F1"]),
                         fontsize=7, xytext=(3, 3), textcoords="offset points")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("riasztas / nap (log)")
    axes[1].set_ylabel("tranzakcio-szintu F1")
    axes[1].set_title("Terheles vs. teljesitmeny")
    fig.suptitle("7. fazis  Kiertekeles injektalt hibakon", fontsize=12)
    savefig(fig, "08_kiertekeles.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
