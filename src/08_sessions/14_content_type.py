"""
M3b: a csoportdefinicio bovitese a valasz tartalomtipusaval.

    M2   = path + muvelet + metodus                         (jelenlegi)
    M3   = M2 + munkamenet-fazis
    M3b  = M3 + a VALASZ content-type-ja (json / multipart)
    M4   = relativ kuszob (sajat munkamenet, azonos tipus)

Az M3b hierarchikus visszaesessel dolgozik: ha egy (path, muvelet, metodus,
fazis, tartalom) csoportban < 30 megfigyeles van, a kuszob az M3 csoportjabol
jon, ha az is kicsi, a globalisbol. Ezt a `threshold_source` mezo jelzi.

A 10. diagnosztika alapjan a cellaazonosito NEM kerul be: a cellak 80,2%-a
egyetlen munkamenetben lathato, tehat tulnyomoreszt a munkamenet proxyja.
A tartalomtipus ezzel szemben munkameneten BELUL is magyaraz (44/44
munkamenetben azonos iranyban, Wilcoxon p = 7,6e-09).

Minden tablazat harom retegben: teljes / A (eletciklus) / B (tartos) osztaly.

Hasznalat:
    python src/08_sessions/14_content_type.py
    python src/08_sessions/14_content_type.py --repeats 5 --n-sessions 40
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from _common import (DEFAULT_PARQUET, REPORT_DIR, ensure_dirs, header,
                     load_built, savefig, sub)
from relative_threshold import (GROUP_ABS, GROUP_PHASE, SHRINK_W,
                                iqr_threshold, loo_median)

REPORT_NAME = "14_content_type.txt"

# az A / B osztaly hatara (a 09. diagnosztika ota ezt hasznaljuk)
CLASS_SPLIT = 100
# ennel kisebb csoport visszaesik a szulo-szintre
MIN_GROUP = 30
GROUP_CONTENT = GROUP_PHASE + ["tartalom"]        # valasz content-type
GROUP_CONTENT_REQ = GROUP_PHASE + ["tartalom_k"]  # keres content-type

# injektalas
T1_FACTOR, T2_MAX, T3_FACTOR, T4_FACTOR = 1.5, 2.0, 5.0, 3.0
T2_MIN_LABEL = 1.2
A_MIN, A_MAX = 5, 50          # A osztaly: a teljes munkamenet az egyseg
B_WINDOW = 200                # B osztaly: osszefuggo ablak a munkameneten belul


# --------------------------------------------------------------------------
# Adat
# --------------------------------------------------------------------------

def build() -> pd.DataFrame:
    tx, sess = load_built()
    raw = pd.read_parquet(DEFAULT_PARQUET,
                          columns=["cdr_id", "message_id", "http2_content_type"])
    rsp = raw[raw["message_id"] == 2].drop_duplicates("cdr_id").set_index("cdr_id")
    req = raw[raw["message_id"] == 1].drop_duplicates("cdr_id").set_index("cdr_id")

    s = tx[tx["session_key"].notna()].copy()
    s["resp_ct"] = rsp["http2_content_type"].reindex(s.index)
    s["req_ct"] = req["http2_content_type"].reindex(s.index)
    s["tartalom"] = _level(s["resp_ct"])      # a valasz tipusa -- ez a kert M3b
    s["tartalom_k"] = _level(s["req_ct"])     # a keres tipusa -- ezt validalta a 10.

    giants = sess[sess["session_length"] >= CLASS_SPLIT].index
    s["osztaly"] = np.where(s["session_key"].isin(giants), "B", "A")
    return s


def _level(ct: pd.Series) -> np.ndarray:
    return np.where(ct.isna(), "nincs",
                    np.where(ct.astype(str).str.startswith("multipart"),
                             "multipart", "json"))


def check_content_source(s: pd.DataFrame) -> None:
    """A 10. diagnosztika a KERES tartalomtipusan igazolta a hatast."""
    sub("Ellenorzes: a valasz es a keres tartalomtipusa mennyire egyezik?")
    ct = pd.crosstab(s["tartalom_k"].rename("keres"), s["tartalom"].rename("valasz"))
    print(ct.to_string())
    agree = float((s["tartalom_k"] == s["tartalom"]).mean())
    print(f"\n  egyezes: {agree * 100:.1f}%")
    print("  A 10. diagnosztika a KERES tipusan igazolta a munkameneten beluli")
    print("  hatast. Ha az egyezes nem teljes, az M3b szigoruan veve a keres")
    print("  tipusan validalt -- ezt a dolgozatban ki kell mondani.")


# --------------------------------------------------------------------------
# Kuszobok
# --------------------------------------------------------------------------

def _group_threshold(s: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.Series:
    grp = s.groupby(cols, dropna=False, observed=True)["rtt_ms"]
    q1 = grp.transform(lambda x: x.quantile(0.25))
    q3 = grp.transform(lambda x: x.quantile(0.75))
    n = grp.transform("size")
    return (q3 + k * (q3 - q1)).where(n >= MIN_GROUP)


def thresholds(s: pd.DataFrame) -> tuple[dict[str, pd.Series], pd.Series]:
    """M2 / M3 / M3b / M4 jelolok. Visszaadja a threshold_source-t is."""
    glob = iqr_threshold(s["rtt_ms"])

    t_m2 = _group_threshold(s, GROUP_ABS).fillna(glob)
    t_m3 = _group_threshold(s, GROUP_PHASE).fillna(glob)
    t_m3b_own = _group_threshold(s, GROUP_CONTENT)

    source = pd.Series("M3b csoport", index=s.index, dtype="object")
    source = source.mask(t_m3b_own.isna(), "M3 tartalek")
    small_m3 = _group_threshold(s, GROUP_PHASE).isna()
    source = source.mask(t_m3b_own.isna() & small_m3, "globalis")
    t_m3b = t_m3b_own.fillna(t_m3)

    # ugyanez a KERES tartalomtipusaval -- ezt a valtozot validalta a 10. pont
    t_m3bk = _group_threshold(s, GROUP_CONTENT_REQ).fillna(t_m3)

    # M4: relativ, az M2 riasztasi aranyara kalibralva
    group_median = s.groupby(GROUP_PHASE, dropna=False,
                             observed=True)["rtt_ms"].transform("median")
    grp = s.groupby(["session_key", "op"], dropna=False, observed=True)["rtt_ms"]
    n = grp.transform("size")
    loo = grp.transform(lambda v: pd.Series(
        loo_median(v.to_numpy(dtype=float)), index=v.index))
    n_eff = (n - 1).clip(lower=0)
    ref = (n_eff * loo.fillna(group_median) + SHRINK_W * group_median) / (n_eff + SHRINK_W)
    score = s["rtt_ms"] / ref

    flags = {
        "M2": s["rtt_ms"] > t_m2,
        "M3": s["rtt_ms"] > t_m3,
        "M3b": s["rtt_ms"] > t_m3b,
        "M3b-k": s["rtt_ms"] > t_m3bk,
    }
    k = float(score.quantile(1 - flags["M2"].mean()))
    flags["M4"] = score > k
    return flags, source


# --------------------------------------------------------------------------
# 1. Osszehasonlitas
# --------------------------------------------------------------------------

def comparison(s: pd.DataFrame, flags: dict[str, pd.Series], days: float) -> None:
    header("1. M2 / M3 / M3b / M4 OSSZEHASONLITASA")
    status = s["status_code"].astype(str)
    independent = status.isin(["500", "409", "408", "504"]) | ~s["has_response"]

    for label, mask in strata(s):
        sub(f"{label}  (n = {int(mask.sum()):,} tranzakcio, "
            f"{s.loc[mask, 'session_key'].nunique():,} munkamenet)")
        ind = independent & mask
        rows = []
        for name, flag in flags.items():
            f = flag & mask
            rows.append({
                "modszer": name,
                "riasztas": int(f.sum()),
                "riasztas %": round(f.sum() / mask.sum() * 100, 2),
                "riasztas/nap": round(f.sum() / days, 1),
                "erintett munkamenet": s.loc[f, "session_key"].nunique(),
                "fuggetlen jel": int((f & independent).sum()),
                "fuggetlen jel %": round((f & independent).sum() / max(int(ind.sum()), 1) * 100, 1),
            })
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"  (a retegben {int(ind.sum())} fuggetlen hibajel van)")


def strata(s: pd.DataFrame):
    yield "TELJES", pd.Series(True, index=s.index)
    yield "A osztaly -- eletciklus", s["osztaly"] == "A"
    yield "B osztaly -- tartos", s["osztaly"] == "B"


# --------------------------------------------------------------------------
# 2. Injektalas es kiertekeles
# --------------------------------------------------------------------------

def inject(s: pd.DataFrame, n_sessions: int, rng: np.random.Generator) -> pd.DataFrame:
    """Negy hibatipus, mindket osztalyban.

    A osztalyban az egyseg a teljes munkamenet; B osztalyban egy osszefuggo
    B_WINDOW hosszu ablak, mert egy tobb ezer tranzakcios munkamenet egeszet
    eltolni nem realis hibakep, es a kuszoboket is elmozditana.
    """
    out = s.copy()
    out["rtt_orig"] = out["rtt_ms"]
    factor = pd.Series(1.0, index=out.index)
    label = pd.Series(False, index=out.index)
    itype = pd.Series(None, index=out.index, dtype="object")

    size = out.groupby("session_key", observed=True).size()
    pool_a = size[(size.between(A_MIN, A_MAX))
                  & size.index.isin(out.loc[out["osztaly"] == "A", "session_key"])].index
    pool_b = size[size.index.isin(out.loc[out["osztaly"] == "B", "session_key"])].index
    pool_a = np.array(pool_a); rng.shuffle(pool_a)
    pool_b = np.array(pool_b); rng.shuffle(pool_b)

    types = ["T1", "T2", "T3", "T4"]
    per_a = min(n_sessions, len(pool_a) // 4)
    per_b = max(len(pool_b) // 4, 1)

    episodes = []   # (session_key, index-ek, tipus)
    for i, t in enumerate(types):
        for key in pool_a[i * per_a:(i + 1) * per_a]:
            idx = out.index[out["session_key"] == key]
            episodes.append((key, idx, t))
        for key in pool_b[i * per_b:(i + 1) * per_b]:
            idx = out.index[out["session_key"] == key]
            if len(idx) > B_WINDOW:
                start = rng.integers(0, len(idx) - B_WINDOW)
                idx = idx[start:start + B_WINDOW]
            episodes.append((key, idx, t))

    for key, idx, t in episodes:
        if len(idx) == 0:
            continue
        if t == "T1":
            factor[idx] = T1_FACTOR
            label[idx] = True
        elif t == "T2":
            ramp = 1.0 + (T2_MAX - 1.0) * np.arange(len(idx)) / max(len(idx) - 1, 1)
            factor[idx] = ramp
            label[idx] = ramp >= T2_MIN_LABEL
        elif t == "T3":
            hit = idx[rng.integers(0, len(idx))]
            factor[hit] = T3_FACTOR
            label[hit] = True
        elif t == "T4":
            first = out.loc[idx]
            hit = first.index[first["is_create_ok"]]
            if len(hit) == 0:
                hit = idx[:1]
            factor[hit] = T4_FACTOR
            label[hit] = True
        itype[idx] = t

    out["rtt_ms"] = out["rtt_orig"] * factor
    out["y_true"] = label
    out["injected_type"] = itype
    out["injected"] = itype.notna()
    return out


def score(s: pd.DataFrame, flag: pd.Series, mask: pd.Series, days: float) -> dict:
    y = s["y_true"] & mask
    f = flag & mask
    tp = int((f & y).sum()); fp = int((f & ~y).sum()); fn = int((~f & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    inj_keys = set(s.loc[s["injected"] & mask, "session_key"].unique())
    alerted = set(s.loc[f, "session_key"].unique())
    true_hit = set(s.loc[f & y, "session_key"].unique())
    sess_tp = len(true_hit & inj_keys)
    return {
        "tx_prec": round(prec, 3), "tx_rec": round(rec, 3), "tx_F1": round(f1, 3),
        "riasztas/nap": round(f.sum() / days, 1),
        "sess_prec": round(sess_tp / len(alerted), 3) if alerted else 0.0,
        "sess_rec": round(sess_tp / len(inj_keys), 3) if inj_keys else 0.0,
        "vaklarma": len((alerted & inj_keys) - true_hit),
    }


def evaluation(s: pd.DataFrame, days: float, repeats: int, n_sessions: int,
               seed: int) -> None:
    header("2. KIERTEKELES INJEKTALT HIBAKON")
    print(f"  ismetles: {repeats}   A osztaly: teljes munkamenet   "
          f"B osztaly: {B_WINDOW} tranzakcios ablak")
    print("  A kuszoboket az injektalt adaton szamoljuk ujra, ahogy egy uzemelo")
    print("  detektor is tenne; ami nincs injektalva, az negativ.")

    acc = {label: [] for label, _ in strata(s)}
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        inj = inject(s, n_sessions, rng)
        flags, _ = thresholds(inj)
        for label, mask in strata(inj):
            rows = {name: score(inj, flag, mask, days) for name, flag in flags.items()}
            acc[label].append(pd.DataFrame(rows).T)

    for label in acc:
        sub(label)
        mean = sum(acc[label]) / len(acc[label])
        print(mean.round(3).to_string())


# --------------------------------------------------------------------------
# 3. M3 vs M3b
# --------------------------------------------------------------------------

def m3_vs_m3b(s: pd.DataFrame, flags: dict[str, pd.Series],
              source: pd.Series) -> None:
    header("3. MIT VALTOZTAT AZ M3b AZ M3-HOZ KEPEST?")

    sub("A kuszob forrasa (threshold_source)")
    tab = pd.crosstab(source, s["osztaly"])
    tab["osszesen"] = tab.sum(axis=1)
    print(tab.to_string())

    sub("Csoportmeretek es kuszobok a fo muveleten (modify, steady)")
    part = s[(s["op"] == "modify") & (s["session_phase"] == "steady")]
    for col, cim in [("tartalom", "A VALASZ tipusa (M3b)"),
                     ("tartalom_k", "A KERES tipusa (M3b-k)")]:
        g = part.groupby(["osztaly", col], observed=True)["rtt_ms"]
        q1, q3 = g.quantile(0.25), g.quantile(0.75)
        tab = pd.DataFrame({"n": g.size(), "median": g.median().round(2),
                            "Q3+1.5IQR": (q3 + 1.5 * (q3 - q1)).round(2)})
        print(f"\n  {cim}")
        print(tab.to_string())
        # a median-szoras csak az ervenyes meretu csoportokra ertelmes
        b = tab.loc["B"]
        b = b[b["n"] >= MIN_GROUP]
        if len(b) >= 2:
            med = b["median"]
            print(f"    B osztaly median-szoras (n >= {MIN_GROUP} csoportokon): "
                  f"{med.max() / med.min():.2f}x")
            print("    Ez hatarozza meg, van-e mit szegmentalni.")

    added = flags["M3b"] & ~flags["M3"]
    removed = flags["M3"] & ~flags["M3b"]
    sub("Valtozas osztalyonkent")
    rows = []
    for label, mask in strata(s):
        rows.append({
            "reteg": label,
            "M3 riasztas": int((flags["M3"] & mask).sum()),
            "M3b riasztas": int((flags["M3b"] & mask).sum()),
            "uj riasztas": int((added & mask).sum()),
            "megszunt riasztas": int((removed & mask).sum()),
            "M3 munkamenet": s.loc[flags["M3"] & mask, "session_key"].nunique(),
            "M3b munkamenet": s.loc[flags["M3b"] & mask, "session_key"].nunique(),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    sub("Mi kerult be / esett ki? (tartalomtipus szerint)")
    for name, m in [("uj riasztas", added), ("megszunt riasztas", removed)]:
        if m.sum() == 0:
            print(f"  {name}: nincs")
            continue
        print(f"\n  {name} (n = {int(m.sum()):,}) median RTT = "
              f"{s.loc[m, 'rtt_ms'].median():.2f} ms")
        print(pd.crosstab(s.loc[m, "tartalom"], s.loc[m, "osztaly"]).to_string())


# --------------------------------------------------------------------------
# Abra
# --------------------------------------------------------------------------

def figures(s: pd.DataFrame, flags: dict[str, pd.Series], days: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    names = list(flags)
    colors = {"A": "#ef6c00", "B": "#1f4e79"}

    x = np.arange(len(names))
    for i, (cls, color) in enumerate(colors.items()):
        mask = s["osztaly"] == cls
        vals = [s.loc[flags[n] & mask, "session_key"].nunique() for n in names]
        axes[0].bar(x + (i - 0.5) * 0.38, vals, 0.38, color=color,
                    label=f"{cls} osztaly")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names)
    axes[0].set_ylabel("erintett munkamenet")
    axes[0].set_title("Riasztassal erintett munkamenetek")
    axes[0].legend(fontsize=8)

    part = s[(s["op"] == "modify") & (s["session_phase"] == "steady")]
    groups, labels = [], []
    for cls in ["A", "B"]:
        for t in ["json", "multipart"]:
            v = part[(part["osztaly"] == cls) & (part["tartalom"] == t)]["rtt_ms"]
            if len(v) >= 30:
                groups.append(v.dropna().values)
                labels.append(f"{cls}\n{t}\nn={len(v):,}")
    axes[1].boxplot(groups, tick_labels=labels, showfliers=False)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("RTT (ms, log)")
    axes[1].set_title("steady `modify` RTT osztaly x tartalomtipus")
    axes[1].tick_params(axis="x", labelsize=7)

    fig.suptitle("14  M3b: a csoportdefinicio bovitese a tartalomtipussal",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, "14_tartalomtipus.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def run(repeats: int, n_sessions: int, seed: int, plot: bool) -> None:
    s = build()
    days = (s["start_time"].max() - s["start_time"].min()).total_seconds() / 86400

    header("0. ELOKESZITES")
    print(f"  tranzakcio:  {len(s):,}")
    print(f"  A osztaly (munkamenet < {CLASS_SPLIT} tranzakcio): "
          f"{int((s['osztaly'] == 'A').sum()):,}")
    print(f"  B osztaly (>= {CLASS_SPLIT}): {int((s['osztaly'] == 'B').sum()):,}")
    sub("A valasz tartalomtipusa")
    print(pd.crosstab(s["tartalom"], s["osztaly"]).to_string())
    check_content_source(s)

    flags, source = thresholds(s)
    comparison(s, flags, days)
    evaluation(s, days, repeats, n_sessions, seed)
    m3_vs_m3b(s, flags, source)
    if plot:
        figures(s, flags, days)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-sessions", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        run(args.repeats, args.n_sessions, args.seed, plot=not args.no_plot)
    text = buffer.getvalue()

    out = REPORT_DIR / REPORT_NAME
    out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print(f"\n  [riport] {out}")


if __name__ == "__main__":
    main()
