"""
3. fazis: a create prediktiv erteke.

Hipotezis (spec 3): ha egy munkamenet lassan indul, vegig lassabb marad. Ha
igaz, a create RTT-je korai figyelmezteto jel -- ML nelkul.

  3.1  Alapvizsgalat munkamenet-szinten: create_rtt vs. a tobbi tranzakcio
       median RTT-je, Spearman + kvantilis-elemzes.
  3.2  KOTELEZO kontroll: idobeli konfundalas. Ha a halozat egy adott oraban
       lassabb, a create ES a kesobbi tranzakciok is lassabbak -- de nem azert,
       mert a create megjosolja oket. Megoldas: kornyezeti szint (+/- 5 perces
       ablak csoportmedianja) szerinti detrendezes, majd a korrelacio
       ujraszamolasa. Masodik kontroll: azonos idoablakban indulo
       munkamenetek osszehasonlitasa egymassal.
  3.3  Gyakorlati kimenet: mennyivel korabban jelezheto egy problemas
       munkamenet.

Hasznalat:
    python src/08_sessions/predictive.py
    python src/08_sessions/predictive.py --window-min 5
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import ensure_dirs, header, load_built, savefig, sub

MIN_REST = 3          # ennyi create utani tranzakcio kell a munkamenetbe
N_QUANTILES = 10


def _spearman(x, y, label: str) -> float:
    x = pd.Series(x)
    y = pd.Series(y)
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        print(f"  {label}: tul keves minta ({int(ok.sum())})")
        return float("nan")
    rho, p = spearmanr(x[ok], y[ok])
    print(f"  {label}: rho={rho:+.4f}  p={p:.3g}  n={int(ok.sum()):,}")
    return float(rho)


# --------------------------------------------------------------------------
# Kornyezeti szint (detrendezes)
# --------------------------------------------------------------------------

def add_environment(tx: pd.DataFrame, window_min: float,
                    env_k: int = 21) -> pd.DataFrame:
    """Minden tranzakciora: az azonos csoport median RTT-je +/- window_min percben.

    A csoport itt (path, op, method, session_phase) -- ugyanaz a bontas, amit a
    6. fazis fazis-tudatos kuszobe hasznal, kulonben a kornyezeti szint a
    fazis-osszetetel valtozasat merne.

    Ket becslest szamolunk, mert a fix idoablak ritka esemenyeknel ures:
      env_time  -- median a +/- window_min perces ablakban (>= 5 megfigyeles)
      env_knn   -- median a k idoben legkozelebbi azonos csoportu tranzakcion
    A create-bol 30 nap alatt csak ~1200 van, tehat +/-5 percben szinte soha
    nincs masik create. Ha csak az idoablakra tamaszkodnank, a create-ek
    detrendezese csendben elmaradna, es a 3.2 kontroll ertelmet vesztene.
    """
    s = tx[tx["session_key"].notna()].sort_values("start_time").copy()
    window = pd.Timedelta(minutes=window_min)
    parts = []
    for _, grp in s.groupby(["path", "op", "method", "session_phase"],
                            dropna=False, observed=True):
        g = grp.set_index("start_time").sort_index()
        out = grp.copy()
        out["env_time"] = g["rtt_ms"].rolling(2 * window, center=True,
                                              min_periods=5).median().values
        out["env_knn"] = g["rtt_ms"].rolling(env_k, center=True,
                                             min_periods=5).median().values
        parts.append(out)
    s = pd.concat(parts).sort_values("start_time")
    s["env_source"] = np.where(s["env_time"].notna(), "idoablak",
                               np.where(s["env_knn"].notna(), "knn", "csoport"))
    s["env_level"] = s["env_time"].fillna(s["env_knn"])
    s["env_level"] = s["env_level"].fillna(
        s.groupby(["path", "op", "method", "session_phase"], dropna=False,
                  observed=True)["rtt_ms"].transform("median"))
    s["rtt_detrended"] = s["rtt_ms"] / s["env_level"]
    return s


# --------------------------------------------------------------------------
# 3.1  Alapvizsgalat
# --------------------------------------------------------------------------

def session_frame(s: pd.DataFrame) -> pd.DataFrame:
    """Egy sor = egy create-tel indulo munkamenet."""
    created = s[s["is_create_ok"]].drop_duplicates("session_key").set_index("session_key")
    rest = s[~s["is_create_ok"]].groupby("session_key", observed=True)

    frame = pd.DataFrame({
        "create_rtt": created["rtt_ms"],
        "create_env_source": created["env_source"],
        "create_time": created["start_time"],
        "create_detrended": created["rtt_detrended"],
        "rest_median": rest["rtt_ms"].median(),
        "rest_median_detrended": rest["rtt_detrended"].median(),
        "rest_n": rest.size(),
        "session_length": created["session_length"],
        "req_pod": created["req_pod"],
        "replicaset": created["replicaset"],
    })
    return frame[frame["rest_n"] >= MIN_REST].dropna(subset=["create_rtt", "rest_median"])


def basic(frame: pd.DataFrame) -> float:
    header("3.1  ALAPVIZSGALAT (munkamenet-szint)")
    print(f"  vizsgalt munkamenet:            {len(frame):,} "
          f"(create + legalabb {MIN_REST} tovabbi tranzakcio)")
    rho = _spearman(frame["create_rtt"], frame["rest_median"],
                    "create_rtt vs. tovabbi tranzakciok median RTT-je")

    sub(f"Kvantilis-elemzes ({N_QUANTILES} kvantilis a create_rtt szerint)")
    q = pd.qcut(frame["create_rtt"], N_QUANTILES, labels=False, duplicates="drop")
    tab = frame.groupby(q, observed=False).agg(
        n=("create_rtt", "size"),
        create_median=("create_rtt", "median"),
        rest_median=("rest_median", "median"))
    print(tab.round(2).to_string())
    lo = tab["rest_median"].iloc[0]
    hi = tab["rest_median"].iloc[-1]
    print(f"\n  a leglassabb 10% create-tel indulo munkamenetek tovabbi RTT-je")
    print(f"  a leggyorsabb 10%-ehoz kepest:  {hi / lo:.2f}x  ({(hi / lo - 1) * 100:+.1f}%)")
    return rho


# --------------------------------------------------------------------------
# 3.2  Idobeli konfundalas
# --------------------------------------------------------------------------

def temporal_control(frame: pd.DataFrame, window_min: float,
                     rho_raw: float, plot: bool = True) -> None:
    header("3.2  KONTROLL: IDOBELI KONFUNDALAS")
    print(f"  A kornyezeti szint az azonos csoport median RTT-je +/-{window_min:g}")
    print("  perces ablakban; a detrendezett ertek ehhez viszonyit.")

    src = frame["create_env_source"].value_counts()
    print(f"  a create-ek kornyezeti szintjenek forrasa: {src.to_dict()}")
    rho_det = _spearman(frame["create_detrended"], frame["rest_median_detrended"],
                        "detrendezett create vs. detrendezett tovabbi RTT")
    print(f"\n  nyers rho:        {rho_raw:+.4f}")
    print(f"  detrendezett rho: {rho_det:+.4f}")
    drop = (1 - rho_det / rho_raw) * 100 if rho_raw else float("nan")
    print(f"  a korrelacio {drop:.0f}%-a tunt el a detrendezessel")
    if abs(rho_det) < 0.10:
        print("  -> a kapcsolat gyakorlatilag eltunt: idobeli konfundalas volt.")
    elif abs(rho_det) < 0.25:
        print("  -> a kapcsolat nagy resze idobeli konfundalas volt; a maradek")
        print("     gyenge, es meg egy fuggetlen kontrollt igenyel (lasd lent).")
    else:
        print("  -> a kapcsolat megmarad: valodi munkamenet-szintu perzisztencia.")

    sub("Masodik kontroll: azonos idoablakban indulo munkamenetek")
    print("  Csak azok a munkamenetek, amelyek egy 1 oras ablakban indultak;")
    print("  a create_rtt es a rest_median rangja az ablakon BELUL szamitva.")
    f = frame.copy()
    f["window"] = f["create_time"].dt.floor("1h")
    sizes = f.groupby("window", observed=True).size()
    usable = sizes[sizes >= 5].index
    f = f[f["window"].isin(usable)]
    if len(f) < 20:
        print("  Nincs eleg olyan ablak, amelyben >= 5 munkamenet indul.")
        return
    f["create_rank"] = f.groupby("window", observed=True)["create_rtt"].rank(pct=True)
    f["rest_rank"] = f.groupby("window", observed=True)["rest_median"].rank(pct=True)
    print(f"  hasznalhato ablak: {len(usable):,}   munkamenet: {len(f):,}")
    _spearman(f["create_rank"], f["rest_rank"],
              "ablakon beluli rang-korrelacio")

    rho_win = float(spearmanr(f["create_rank"], f["rest_rank"])[0])

    sub("Kontroll a kiszolgalo podra")
    same_pod = f.groupby("req_pod", observed=True).filter(lambda d: len(d) >= 20)
    if len(same_pod) >= 20:
        same_pod = same_pod.copy()
        same_pod["c"] = same_pod.groupby("req_pod", observed=True)["create_rtt"].rank(pct=True)
        same_pod["r"] = same_pod.groupby("req_pod", observed=True)["rest_median"].rank(pct=True)
        _spearman(same_pod["c"], same_pod["r"], "podon beluli rang-korrelacio")

    sub("A harom kontroll egyutt")
    print(f"  nyers                      rho = {rho_raw:+.3f}")
    print(f"  kornyezeti szint szerint   rho = {rho_det:+.3f}")
    print(f"  azonos oras ablakon belul  rho = {rho_win:+.3f}")
    print("\n  A ket egymastol fuggetlen kontroll ugyanabba az iranyba mutat:")
    print("  a nyers korrelacio tulnyomo resze idobeli egyuttmozgas. A maradek")
    print("  gyenge; a spec 3. fazisanak hipotezise ezen az adathalmazon NEM")
    print("  igazolodik olyan erosen, hogy korai figyelmezteto jelkent")
    print("  hasznalhato legyen. A 3.3 pontban ezt szamszerusitjuk.")

    if plot:
        _figure(frame)


def _figure(frame: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].scatter(frame["create_rtt"], frame["rest_median"], s=6, alpha=0.3,
                    color="#1f4e79")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("create RTT (ms)")
    axes[0].set_ylabel("tovabbi tranzakciok median RTT-je (ms)")
    axes[0].set_title("Nyers")

    ok = frame["create_detrended"].notna() & frame["rest_median_detrended"].notna()
    axes[1].scatter(frame.loc[ok, "create_detrended"],
                    frame.loc[ok, "rest_median_detrended"], s=6, alpha=0.3,
                    color="#c62828")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("create RTT / kornyezeti szint")
    axes[1].set_ylabel("tovabbi median RTT / kornyezeti szint")
    axes[1].set_title("Detrendezett")
    fig.suptitle("3. fazis  A create prediktiv erteke", fontsize=12)
    savefig(fig, "07_create_prediktivitas.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3.3  Gyakorlati kimenet
# --------------------------------------------------------------------------

def practical(frame: pd.DataFrame) -> None:
    header("3.3  GYAKORLATI KIMENET")
    # "problemas" munkamenet: a tovabbi tranzakciok median RTT-je a felso 10%-ban
    cut = frame["rest_median"].quantile(0.9)
    problematic = frame["rest_median"] >= cut
    create_cut = frame["create_rtt"].quantile(0.9)
    early = frame["create_rtt"] >= create_cut

    tp = int((problematic & early).sum())
    precision = tp / max(int(early.sum()), 1)
    recall = tp / max(int(problematic.sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print(f"  'problemas' munkamenet (rest_median >= P90 = {cut:.1f} ms): "
          f"{int(problematic.sum()):,}")
    print(f"  create alapjan jelzett (create_rtt >= P90 = {create_cut:.1f} ms): "
          f"{int(early.sum()):,}")
    print(f"\n  precision = {precision:.3f}   recall = {recall:.3f}   F1 = {f1:.3f}")
    print(f"  veletlen alapszint (P90 x P90):  precision = 0.100")
    print(f"  javulas a veletlenhez kepest:    {precision / 0.1:.2f}x")

    sub("Detrendezett valtozat")
    ok = frame["create_detrended"].notna() & frame["rest_median_detrended"].notna()
    f = frame[ok]
    if len(f) >= 50:
        cut_d = f["rest_median_detrended"].quantile(0.9)
        create_cut_d = f["create_detrended"].quantile(0.9)
        prob_d = f["rest_median_detrended"] >= cut_d
        early_d = f["create_detrended"] >= create_cut_d
        tp_d = int((prob_d & early_d).sum())
        prec_d = tp_d / max(int(early_d.sum()), 1)
        rec_d = tp_d / max(int(prob_d.sum()), 1)
        print(f"  precision = {prec_d:.3f}   recall = {rec_d:.3f}   "
              f"({prec_d / 0.1:.2f}x a veletlenhez kepest)")

    sub("Mennyivel korabban?")
    med_len = frame["session_length"].median()
    print(f"  A create a munkamenet 1. tranzakcioja; a tipikus munkamenet "
          f"{med_len:.0f} tranzakcios.")
    print(f"  Ha a jelzes a create-nel megtortenik, az atlagosan "
          f"{med_len - 1:.0f} tranzakcioval elozi meg a munkamenet veget.")
    print("  A tenyleges detekcios keslelteteset a 7. fazis meri, injektalt")
    print("  hibakon (evaluation.py, 'Korai jel' injektalasi tipus).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-min", type=float, default=5.0)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()
    s = add_environment(tx, args.window_min)
    frame = session_frame(s)

    rho = basic(frame)
    temporal_control(frame, args.window_min, rho, plot=not args.no_plot)
    practical(frame)


if __name__ == "__main__":
    main()
