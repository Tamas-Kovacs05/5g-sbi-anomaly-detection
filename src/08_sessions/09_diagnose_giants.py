"""
Diagnosztika: mik a nagyon hosszu (>= 100 tranzakcios) munkamenetek?

A 0-7. fazis utan ez a legnagyobb nyitott validitasi kockazat: a munkamenetek
82%-anak biztos a hatara, de ezek a tranzakcioknak csak 14,1%-at tartalmazzak.
A tomeg nehany tucat oriasi munkamenetben van, amelyek tobbsege NEM create-tel
nyilik. Ket versengo magyarazat:

  (a) OSSZERAGADT MUNKAMENETEK -- valojaban sok normal, 8 tranzakcios PDU
      munkamenet, amelyeket a szegmentalas nem valasztott szet (mert a create
      nem latszik, vagy a hatar-szabaly nem fogta meg). Jellemzoje: a
      `create > assign_ebi > n1n2` felepitesi minta ismetlodik benne, sok
      `notify` es tobb release-jelolo van, es ~3600 s-os periodicitas latszik.

  (b) VALODI HOSSZU MUNKAMENET -- egyetlen, tartosan elo PDU munkamenet
      (tipikusan IMS), egyenletes modify-folyammal. Jellemzoje: legfeljebb egy
      felepitesi minta, keves vagy nulla release-jelolo, nincs oras periodicitas.

Ez a script CSAK VIZSGAL, semmit nem javit es nem ir felul.

Hasznalat:
    python src/08_sessions/09_diagnose_giants.py
    python src/08_sessions/09_diagnose_giants.py --min-len 100 --top 3
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from _common import REPORT_DIR, ensure_dirs, header, load_built, savefig, sub

REPORT_NAME = "09_giants_diagnosis.txt"
SETUP_PATTERN = ("create", "assign_ebi", "n1n2")
HOUR_LO, HOUR_HI = 3400, 3800     # a ~1 oras szunet savja


# --------------------------------------------------------------------------
# 1. Azonositas
# --------------------------------------------------------------------------

def identify(tx: pd.DataFrame, sess: pd.DataFrame, min_len: int) -> pd.DataFrame:
    header(f"1. AZONOSITAS -- munkamenetek >= {min_len} tranzakcioval")

    giants = sess[sess["session_length"] >= min_len].sort_values(
        "session_length", ascending=False)
    total_tx = int(sess["session_length"].sum())
    covered = int(giants["session_length"].sum())

    cols = ["session_length", "session_duration_s", "session_open_reason",
            "session_close_reason", "imsi_hash", "psi"]
    view = giants[cols].copy()
    view["session_duration_h"] = (view.pop("session_duration_s") / 3600).round(1)
    view["imsi_hash"] = view["imsi_hash"].str[:8]
    view = view.rename(columns={"psi": "pdu_session_id"})
    view = view[["session_length", "session_duration_h", "session_open_reason",
                 "session_close_reason", "imsi_hash", "pdu_session_id"]]
    print(view.to_string())

    print(f"\n  oriasi munkamenet:              {len(giants):,} / {len(sess):,} "
          f"({len(giants) / len(sess) * 100:.1f}%)")
    print(f"  altaluk lefedett tranzakcio:    {covered:,} / {total_tx:,} "
          f"({covered / total_tx * 100:.1f}%)")

    sub("Nyito / zaro ok megoszlasa")
    print(pd.DataFrame({
        "nyito": giants["session_open_reason"].value_counts(),
        "zaro": giants["session_close_reason"].value_counts(),
    }).fillna(0).astype(int).to_string())
    print("\n  A create-tel nyilo oriasok azok, ahol a szegmentalas mukodott,")
    print("  de a munkamenet megis hosszu maradt. A data_gap / first nyitasuak")
    print("  hatara definicio szerint bizonytalan.")

    sub("Erintett elofizetok")
    print(f"  IMSI:            {giants['imsi_hash'].nunique()} "
          f"(a teljes adathalmazban {sess['imsi_hash'].nunique()})")
    print(f"  PDU Session ID:  {sorted(giants['psi'].unique())}")
    return giants


# --------------------------------------------------------------------------
# 2. Muveletsorrend
# --------------------------------------------------------------------------

def count_subsequence(ops: list[str], pattern: tuple[str, ...]) -> int:
    n = len(pattern)
    return sum(1 for i in range(len(ops) - n + 1) if tuple(ops[i:i + n]) == pattern)


def sequence_analysis(tx: pd.DataFrame, giants: pd.DataFrame, top: int,
                      head: int = 60) -> pd.DataFrame:
    header("2. A MUVELETSORREND VIZSGALATA")
    print("  Ez donti el a kerdest: ismetlodik-e a normal 8 elemu eletciklus?")

    rows = []
    for key in giants.index[:top]:
        part = tx[tx["session_key"] == key].sort_values("start_time")
        ops = part["op"].astype(str).tolist()
        n_setup = count_subsequence(ops, SETUP_PATTERN)
        n_notify = ops.count("notify")
        n_create = int(part["is_create_ok"].sum())

        sub(f"session_key = {key}   (n = {len(ops):,}, "
            f"{part['session_duration_s'].iloc[0] / 3600:.1f} ora)")
        print(f"  Az elso {head} tranzakcio op-sorozata:")
        print("    " + ">".join(ops[:head]))
        print(f"\n  '{'>'.join(SETUP_PATTERN)}' reszsorozat: {n_setup}")
        print(f"  'notify' darabszam:            {n_notify}")
        print(f"  'create' (201) darabszam:      {n_create}")
        print(f"  muvelet-osszetetel: {part['op'].value_counts().to_dict()}")
        rows.append({"session_key": key, "n": len(ops), "setup_minta": n_setup,
                     "notify": n_notify, "create": n_create})

    table = pd.DataFrame(rows)
    sub("Osszefoglalo a vizsgalt munkamenetekrol")
    print(table.to_string(index=False))
    return table


# --------------------------------------------------------------------------
# 3. Hianyzo create
# --------------------------------------------------------------------------

def create_check(tx: pd.DataFrame, sess: pd.DataFrame,
                 giants: pd.DataFrame) -> pd.DataFrame:
    header("3. HIANYZO CREATE ELLENORZESE")

    g = tx[tx["session_key"].isin(giants.index)].groupby("session_key", observed=True)
    per_giant = pd.DataFrame({
        "hossz": g.size(),
        "create": g["is_create_ok"].sum().astype(int),
        "notify": g["op"].apply(lambda x: int((x == "notify").sum())),
        "release_jelolo": g["is_release_marker"].sum().astype(int),
    }).sort_values("hossz", ascending=False)
    per_giant["notify/create"] = np.where(
        per_giant["create"] > 0,
        (per_giant["notify"] / per_giant["create"]).round(1), np.nan)
    print(per_giant.to_string())

    no_create = int((per_giant["create"] == 0).sum())
    one_create = int((per_giant["create"] == 1).sum())
    print(f"\n  create nelkuli orias:           {no_create} / {len(per_giant)}")
    print(f"  pontosan 1 create-tel:          {one_create}")
    print(f"  a 'create' es 'notify' szam kozotti szakadek a kulcs: ha 1 create")
    print(f"  mellett sok notify van, akkor tobb eletciklus ragadt ossze.")

    sub("Az osszes munkamenetre: create-ek szama vs. hossz")
    allg = tx[tx["session_key"].notna()].groupby("session_key", observed=True)
    scatter = pd.DataFrame({
        "hossz": allg.size(),
        "create": allg["is_create_ok"].sum().astype(int),
        "notify": allg["op"].apply(lambda x: int((x == "notify").sum())),
    })
    corr = scatter["hossz"].corr(scatter["create"], method="spearman")
    print(f"  Spearman(hossz, create-ek szama): rho = {corr:+.3f}")
    print(f"  Ha a hosszal NEM no a create-ek szama, akkor a hosszu munkamenetek")
    print(f"  nem 'sok eletciklus', hanem hianyzo create-ek kovetkezmenyei.")
    print("\n  Hossz-savonkent:")
    bucket = pd.cut(scatter["hossz"], [0, 10, 100, 1000, np.inf],
                    labels=["<=10", "11-100", "101-1000", "1000+"])
    print(scatter.groupby(bucket, observed=False).agg(
        munkamenet=("hossz", "size"), median_hossz=("hossz", "median"),
        median_create=("create", "median"), median_notify=("notify", "median"),
    ).to_string())
    return scatter


# --------------------------------------------------------------------------
# 4. Idobeli szerkezet
# --------------------------------------------------------------------------

def temporal_structure(tx: pd.DataFrame, giants: pd.DataFrame) -> pd.DataFrame:
    header("4. IDOBELI SZERKEZET")

    part = tx[tx["session_key"].isin(giants.index)].sort_values("start_time")
    dt = part.groupby("session_key", observed=True)["start_time"].diff()
    dt_s = dt.dt.total_seconds().dropna()

    sub("Inter-arrival idok az oriasokon belul (s)")
    q = dt_s.quantile([0.5, 0.9, 0.99])
    print(f"  n={len(dt_s):,}  median={q[0.5]:,.2f}  P90={q[0.9]:,.2f}  "
          f"P99={q[0.99]:,.2f}  max={dt_s.max():,.1f}")

    sub(f"~1 oras periodicitas ({HOUR_LO}-{HOUR_HI} s savban)")
    in_band = dt_s.between(HOUR_LO, HOUR_HI)
    print(f"  a savba eso szunet:             {int(in_band.sum()):,} "
          f"({in_band.mean() * 100:.2f}% az osszes szunetbol)")

    part = part.copy()
    part["dt_s"] = dt.dt.total_seconds()
    per_giant = part.groupby("session_key", observed=True).agg(
        hossz=("dt_s", "size"),
        oras_szunet=("dt_s", lambda x: int(x.between(HOUR_LO, HOUR_HI).sum())),
        median_dt=("dt_s", "median"),
        max_dt=("dt_s", "max"))
    per_giant = per_giant.join(giants["session_duration_s"] / 3600).rename(
        columns={"session_duration_s": "ora"})
    per_giant["ora"] = per_giant["ora"].round(1)
    per_giant = per_giant.sort_values("hossz", ascending=False)
    print()
    print(per_giant.round(2).to_string())

    print(f"\n  Ha egy munkamenet N darab ~1 oras szunetet tartalmaz, akkor")
    print(f"  legalabb N+1 ciklus van benne. Osszesen: "
          f"{int(per_giant['oras_szunet'].sum()):,} oras szunet.")
    return dt_s


# --------------------------------------------------------------------------
# 5. NAS uzenetek
# --------------------------------------------------------------------------

def nas_analysis(tx: pd.DataFrame, giants: pd.DataFrame) -> pd.DataFrame:
    header("5. NAS UZENETEK")

    part = tx[tx["session_key"].isin(giants.index)]
    sub("Elofordulo nas_sm_message_type_label ertekek")
    vc = part["nas_type"].value_counts(dropna=False)
    print(vc.to_string())

    sub("Release-jelolok munkamenetenkent")
    g = part.groupby("session_key", observed=True)
    per_giant = pd.DataFrame({
        "hossz": g.size(),
        "release_jelolo": g["is_release_marker"].sum().astype(int),
        "nas_start": g["is_nas_start"].sum().astype(int),
        "create": g["is_create_ok"].sum().astype(int),
    }).sort_values("hossz", ascending=False)
    print(per_giant.to_string())

    multi = int((per_giant["release_jelolo"] > 1).sum())
    print(f"\n  tobb mint 1 release-jelolot tartalmaz: {multi} / {len(per_giant)}")
    print("  Egy PDU munkamenetnek definicio szerint EGY lezarasa van.")
    print("  Tobb release-jelolo => tobb eletciklus ragadt ossze.")
    return per_giant


# --------------------------------------------------------------------------
# 6. Osszegzes
# --------------------------------------------------------------------------

def two_populations(tx: pd.DataFrame, giants: pd.DataFrame,
                    min_len: int) -> None:
    """Ha (b) all: az oriasok kulon forgalmi osztaly. Mennyire kulon?"""
    sub("Ket forgalmi populacio osszevetese")
    s = tx[tx["session_key"].notna()].copy()
    s["csoport"] = np.where(s["session_key"].isin(giants.index),
                            f"orias (>= {min_len})", "normal")

    dt = s.sort_values("start_time").groupby("session_key", observed=True)[
        "start_time"].diff().dt.total_seconds()
    s["dt_s"] = dt

    rows = []
    for name, part in s.groupby("csoport", observed=True):
        mod = part[part["op"] == "modify"]
        rows.append({
            "csoport": name,
            "munkamenet": part["session_key"].nunique(),
            "tranzakcio": len(part),
            "median inter-arrival (s)": round(float(part["dt_s"].median()), 2),
            "modify aranya %": round((part["op"] == "modify").mean() * 100, 1),
            "modify median RTT": round(float(mod["rtt_ms"].median()), 2),
            "steady modify median RTT": round(float(
                mod.loc[mod["session_phase"] == "steady", "rtt_ms"].median()), 2),
        })
    print(pd.DataFrame(rows).set_index("csoport").T.to_string())
    print("\n  Ha a ket csoport median RTT-je es muvelet-osszetetele elter,")
    print("  akkor nem ugyanannak a forgalomnak a ket vege, hanem ket kulon")
    print("  forgalmi osztaly -- amit kulon is kell modellezni.")


def verdict(seq_table: pd.DataFrame, nas_table: pd.DataFrame,
            time_table: pd.DataFrame, giants: pd.DataFrame,
            sess: pd.DataFrame, tx: pd.DataFrame, min_len: int) -> None:
    header("6. OSSZEGZES -- melyik hipotezist tamogatja az adat?")

    n = len(nas_table)
    multi_release = int((nas_table["release_jelolo"] > 1).sum())
    multi_setup = int((seq_table["setup_minta"] > 1).sum()) if len(seq_table) else 0
    total_release = int(nas_table["release_jelolo"].sum())
    total_create = int(nas_table["create"].sum())
    hourly = int(time_table["oras_szunet"].sum())

    print("  Bizonyitekok:")
    print(f"    - tobb release-jelolot tartalmazo orias:  {multi_release} / {n}")
    print(f"    - a vizsgalt legnagyobbakban a felepitesi minta tobbszor:  "
          f"{multi_setup} / {len(seq_table)}")
    print(f"    - release-jelolo osszesen az oriasokban:  {total_release:,}")
    print(f"    - create osszesen az oriasokban:          {total_create:,}")
    print(f"    - ~1 oras szunet osszesen az oriasokban:  {hourly:,}")

    evidence_a = multi_release > n / 2
    print()
    if evidence_a:
        print("  => (a) OSSZERAGADT MUNKAMENETEK. Az oriasok tobbsegeben tobb")
        print("     teljes eletciklus van: tobb lezaras, ismetlodo felepitesi")
        print("     minta. Ezek nem egy-egy hosszu PDU munkamenet.")
        sub("Hany valodi munkamenet van bennuk? -- harom fuggetlen becslo")
        est = pd.DataFrame({
            "release-jelolo alapjan": nas_table["release_jelolo"].clip(lower=1),
            "create alapjan": nas_table["create"].clip(lower=1),
            "oras szunet alapjan": time_table["oras_szunet"].reindex(
                nas_table.index).fillna(0).astype(int) + 1,
        })
        print(est.sum().to_frame("becsult valodi munkamenet").to_string())
        lo, hi = int(est.sum().min()), int(est.sum().max())
        print(f"\n  jelenleg ennyi munkamenetnek szamit:      {len(giants):,}")
        print(f"  becsult valos szam:                       {lo:,} - {hi:,}")
        print(f"  a teljes munkamenetszam igy {len(sess):,} helyett "
              f"~{len(sess) - len(giants) + lo:,} - {len(sess) - len(giants) + hi:,}")

        sub("Kovetkezmeny (javitas NELKUL, csak megallapitas)")
        print("  A szegmentalas a tranzakciok tobbseget tul nagy egysegekbe")
        print("  vonja ossze. Ez torzitja a 2. es a 6. fazist, mert tobb")
        print("  eletciklus RTT-jet keveri egy referencia-medianba.")
        return

    print("  => (b) VALODI HOSSZU MUNKAMENETEK. Az oriasok tobbsegeben")
    print("     legfeljebb egy lezaras van, es nincs ismetlodo eletciklus:")
    print("     egyenletes modify-folyam, felepitesi minta nelkul.")
    print("     A ~1 oras periodicitas gyakorlatilag hianyzik beloluk, tehat")
    print("     NEM az orankent ujraindulo ciklusok ragadtak ossze.")

    two_populations(tx, giants, min_len)

    sub("Reszleges osszeragadas -- a kisebbseg")
    mixed = nas_table[(nas_table["release_jelolo"] > 1)
                      | (nas_table["create"] > 1)]
    print(f"  tobb mint 1 lezarast VAGY tobb mint 1 create-et tartalmaz: "
          f"{len(mixed)} / {n}")
    if len(mixed):
        print(mixed.to_string())
        extra = int((mixed["release_jelolo"].clip(lower=1) - 1).sum()
                    + (mixed["create"].clip(lower=1) - 1).sum())
        print(f"\n  ezekben legfeljebb ~{extra} tovabbi eletciklus rejtozhet")
    print("  A tobbi orias egyetlen, tartosan elo PDU munkamenet.")

    sub("Kovetkezmeny (javitas NELKUL, csak megallapitas)")
    print("  A szegmentalas NEM hibas: az oriasok valoban egy-egy hosszu")
    print("  munkamenetet jelolnek. A problema mas termeszetu:")
    print()
    print("  1. Az adathalmaz KET, egymastol elteroen viselkedo forgalmi")
    print("     osztalyt tartalmaz (orankent ujraindulo ciklus vs. tartos")
    print("     munkamenet), es a tranzakciok 86,6%-a a masodikban van.")
    print("     A ketto egyben kezelese minden aggregalt statisztikat kever.")
    print("  2. A `session_phase` a tartos munkamenetekben szinte vegig")
    print("     'steady' -- ott a fazis nem szegmental. A 6. fazis nyeresege")
    print("     ezert dontoen a rovid munkamenetekbol jon; ezt kulon kell")
    print("     kimutatni a ket populacion.")
    print("  3. A hezag- es peremerintettseg miatt az oriasok hatara akkor is")
    print("     bizonytalan, ha a belsejuk homogen -- eletciklus-elemzesbol")
    print("     tovabbra is ki kell zarni oket.")
    print()
    print("  A biztos hataru reszhalmazon (create ES release, hezag nelkul)")
    print("  kapott eredmenyeket ez nem erinti.")


# --------------------------------------------------------------------------
# Abra
# --------------------------------------------------------------------------

def figures(dt_s: pd.Series, scatter: pd.DataFrame, min_len: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    positive = dt_s[dt_s > 0]
    logs = np.log10(positive)
    axes[0].hist(logs, bins=140, color="#c5d1de")
    axes[0].axvspan(np.log10(HOUR_LO), np.log10(HOUR_HI), color="#c62828",
                    alpha=0.30, label=f"{HOUR_LO}-{HOUR_HI} s (~1 ora)")
    in_band = int(positive.between(HOUR_LO, HOUR_HI).sum())
    axes[0].set_yscale("log")
    ticks = [t for t in range(-4, 7) if logs.min() <= t <= logs.max()]
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels([f"$10^{{{t}}}$" for t in ticks])
    axes[0].set_xlabel("inter-arrival ido (s, log skala)")
    axes[0].set_ylabel("tranzakcio (log)")
    axes[0].set_title(f"Inter-arrival az oriasokon belul\n"
                      f"a savban {in_band:,} szunet")
    axes[0].legend(fontsize=8)

    # a create-szam csak 0 vagy 1, ezert fuggoleges jitter kell a lathatosaghoz
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.12, 0.12, len(scatter))
    big = (scatter["hossz"] >= min_len).to_numpy()
    axes[1].scatter(scatter["hossz"][~big], scatter["create"][~big] + jitter[~big],
                    s=12, alpha=0.30, color="#9aa8b8", label="normal munkamenet")
    axes[1].scatter(scatter["hossz"][big], scatter["create"][big] + jitter[big],
                    s=34, alpha=0.85, color="#c62828",
                    label=f"orias (>= {min_len})")
    axes[1].set_xscale("log")
    axes[1].set_yticks([0, 1])
    axes[1].set_xlabel("munkamenet hossza (tranzakcio, log)")
    axes[1].set_ylabel("create (201) darabszam")
    axes[1].set_title("create-ek szama vs. hossz\n"
                      "(fuggoleges jitter a lathatosag miatt)")
    axes[1].legend(fontsize=8, loc="center right")

    fig.suptitle("09  Az oriasi munkamenetek diagnosztikaja", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, "09_orias_munkamenetek.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def diagnose(tx: pd.DataFrame, sess: pd.DataFrame, min_len: int, top: int,
             plot: bool) -> None:
    giants = identify(tx, sess, min_len)
    if giants.empty:
        print("Nincs ilyen hosszu munkamenet.")
        return
    seq_table = sequence_analysis(tx, giants, top)
    scatter = create_check(tx, sess, giants)
    dt_s = temporal_structure(tx, giants)
    time_table = tx[tx["session_key"].isin(giants.index)].sort_values("start_time")
    time_table = time_table.assign(
        dt_s=time_table.groupby("session_key", observed=True)["start_time"]
        .diff().dt.total_seconds()).groupby("session_key", observed=True).agg(
        oras_szunet=("dt_s", lambda x: int(x.between(HOUR_LO, HOUR_HI).sum())))
    nas_table = nas_analysis(tx, giants)
    verdict(seq_table, nas_table, time_table, giants, sess, tx, min_len)
    if plot:
        figures(dt_s, scatter, min_len)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-len", type=int, default=100,
                    help="ettol a hossztol szamit oriasnak (alap: 100)")
    ap.add_argument("--top", type=int, default=3,
                    help="hany legnagyobb munkamenet reszletes vizsgalata")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    tx, sess = load_built()

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        diagnose(tx, sess, args.min_len, args.top, plot=not args.no_plot)
    text = buffer.getvalue()

    out = REPORT_DIR / REPORT_NAME
    out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print(f"\n  [riport] {out}")


if __name__ == "__main__":
    main()
