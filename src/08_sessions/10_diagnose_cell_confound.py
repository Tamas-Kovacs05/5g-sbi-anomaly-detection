"""
Diagnosztika: a cellaazonosito valodi szegmentalo valtozo, vagy csak a
munkamenet (illetve a keszulek) proxyja?

A 09. diagnosztika kimutatta, hogy a tartos (B) osztalyban a `modify` RTT-je
3,3x-os szorast mutat tartalomtipus es cellaazonosito szerint. Mielott ezeket
a csoportdefinicioba emelnenk, el kell donteni, hogy a kulonbseg
MUNKAMENETEN BELUL is megvan-e. Ha csak munkamenetek KOZOTT, akkor a valtozo
nem uj informaciot hoz, hanem a munkamenet identitasat tukrozi -- es a
csoportositas valojaban munkamenet-azonositora epulne.

A teszt (a 2.3 onkontrollos vizsgalat logikaja):
  - tobb cellat lato munkamenetekben a cellak kozotti RTT-kulonbseg
    permutacios null-modellhez merve (a cellacimkeket a munkameneten BELUL
    keverjuk ossze, igy a munkamenet-szint kiesik)
  - a tartalomtipusra parositott osszehasonlitas: munkamenetenkent a ket
    tartalomtipus medianjanak kulonbsege, Wilcoxon-probaval

Ez a script CSAK VIZSGAL, semmit nem javit es nem ir felul.

Hasznalat:
    python src/08_sessions/10_diagnose_cell_confound.py
    python src/08_sessions/10_diagnose_cell_confound.py --min-len 100 --iterations 500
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

REPORT_NAME = "10_cell_confound.txt"

# egy cella / tartalomtipus csak ennyi mintatol kerul be az osszehasonlitasba
MIN_CELL_N = 30
MIN_TYPE_N = 20


# --------------------------------------------------------------------------
# Adat-osszeallitas
# --------------------------------------------------------------------------

def build(min_len: int) -> pd.DataFrame:
    """B osztaly, steady fazisu `modify` tranzakciok, cellaval es tartalommal."""
    tx, sess = load_built()
    giants = sess[sess["session_length"] >= min_len].index

    raw = pd.read_parquet(DEFAULT_PARQUET,
                          columns=["cdr_id", "message_id", "http2_content_type",
                                   "nrcgi_nr_ci", "tai_tac"])
    req = raw[raw["message_id"] == 1].drop_duplicates("cdr_id").set_index("cdr_id")

    s = tx[tx["session_key"].isin(giants)].join(
        req[["http2_content_type", "nrcgi_nr_ci", "tai_tac"]], how="left")
    s = s[(s["op"] == "modify") & (s["session_phase"] == "steady")].copy()
    s["tartalom"] = np.where(
        s["http2_content_type"].astype(str).str.startswith("multipart"),
        "multipart", "json")
    s["cella_van"] = s["nrcgi_nr_ci"].notna()
    return s


# --------------------------------------------------------------------------
# 1. Cellak leirasa
# --------------------------------------------------------------------------

def describe_cells(s: pd.DataFrame) -> pd.DataFrame:
    header("1. CELLAK A TARTOS (B) OSZTALYBAN")
    with_cell = s[s["cella_van"]]
    print(f"  steady `modify` tranzakcio:     {len(s):,}")
    print(f"  ebbol cellaazonositoval:        {len(with_cell):,} "
          f"({len(with_cell) / len(s) * 100:.1f}%)")
    print(f"  egyedi cella (NRCGI):           {with_cell['nrcgi_nr_ci'].nunique():,}")
    print(f"  egyedi TAC:                     {with_cell['tai_tac'].nunique():,}")

    per_cell = with_cell.groupby("nrcgi_nr_ci", observed=True).agg(
        tranzakcio=("rtt_ms", "size"),
        munkamenet=("session_key", "nunique"),
        imsi=("imsi_hash", "nunique"),
        median_rtt=("rtt_ms", "median"))
    sub("Cellankent: hany munkamenet, hany IMSI?")
    print(per_cell["munkamenet"].describe(
        percentiles=[0.5, 0.9]).round(2).to_string())
    print()
    print("  munkamenet / cella eloszlas:")
    print(per_cell["munkamenet"].value_counts().sort_index().to_string())
    print("\n  IMSI / cella eloszlas:")
    print(per_cell["imsi"].value_counts().sort_index().to_string())

    one_session = int((per_cell["munkamenet"] == 1).sum())
    one_imsi = int((per_cell["imsi"] == 1).sum())
    print(f"\n  csak EGY munkamenetben lathato cella: {one_session} / {len(per_cell)} "
          f"({one_session / len(per_cell) * 100:.1f}%)")
    print(f"  csak EGY IMSI-hez tartozo cella:      {one_imsi} / {len(per_cell)} "
          f"({one_imsi / len(per_cell) * 100:.1f}%)")
    print("\n  Ha a cellak tulnyomo resze egyetlen munkamenethez tartozik, akkor")
    print("  a cella nagyreszt a munkamenet azonositoja, nem fuggetlen valtozo.")

    sub("A 10 legtobb tranzakciot lato cella")
    print(per_cell.nlargest(10, "tranzakcio").round(2).to_string())
    return per_cell


# --------------------------------------------------------------------------
# 2. Mobilitas: lat-e egy munkamenet tobb cellat?
# --------------------------------------------------------------------------

def mobility(s: pd.DataFrame) -> pd.DataFrame:
    header("2. MOBILITAS -- MUNKAMENET x CELLA")
    with_cell = s[s["cella_van"]]
    per_session = with_cell.groupby("session_key", observed=True).agg(
        tranzakcio=("rtt_ms", "size"),
        cella=("nrcgi_nr_ci", "nunique"),
        tac=("tai_tac", "nunique"))
    per_session = per_session.sort_values("tranzakcio", ascending=False)
    print(per_session.to_string())

    multi = per_session[per_session["cella"] >= 2]
    print(f"\n  munkamenet cellaazonositoval:   {len(per_session)}")
    print(f"  ebbol >= 2 cellat lat:          {len(multi)} "
          f"({len(multi) / len(per_session) * 100:.1f}%)")
    print(f"  ezek tranzakcioi:               {int(multi['tranzakcio'].sum()):,}")
    print("\n  Csak ezeken a munkameneteken lehet a cellat a munkamenettol")
    print("  fuggetlenul vizsgalni -- ez a 3. pont mintaja.")

    sub("Kereszttabla-suruseg: cella x munkamenet")
    ct = pd.crosstab(with_cell["nrcgi_nr_ci"], with_cell["session_key"])
    nonzero = int((ct > 0).sum().sum())
    print(f"  cella x munkamenet parok:       {ct.shape[0]} x {ct.shape[1]} "
          f"= {ct.size:,} cella")
    print(f"  ebbol kitoltott:                {nonzero:,} "
          f"({nonzero / ct.size * 100:.2f}%)")
    print("  A ritka kereszttabla azt jelenti, hogy a cellak es a munkamenetek")
    print("  nagyreszt egy-egy-hez rendelodnek.")
    return per_session


# --------------------------------------------------------------------------
# 3. A cella hatasa MUNKAMENETEN BELUL
# --------------------------------------------------------------------------

def within_session_cell(s: pd.DataFrame, iterations: int,
                        seed: int = 42) -> pd.DataFrame:
    header("3. A CELLA HATASA MUNKAMENETEN BELUL (permutacios teszt)")
    print("  Csak azok a munkamenetek, ahol legalabb 2 cellahoz tartozik")
    print(f"  legalabb {MIN_CELL_N} tranzakcio. A cellacimkeket a munkameneten")
    print("  BELUL keverjuk ossze -- igy a munkamenet-szintu kulonbseg kiesik,")
    print("  es csak a cella sajat hatasa marad.")

    rng = np.random.default_rng(seed)
    with_cell = s[s["cella_van"]]
    rows = []
    for key, part in with_cell.groupby("session_key", observed=True):
        counts = part["nrcgi_nr_ci"].value_counts()
        cells = counts[counts >= MIN_CELL_N].index
        if len(cells) < 2:
            continue
        part = part[part["nrcgi_nr_ci"].isin(cells)]
        rtt = part["rtt_ms"].to_numpy(dtype=float)
        labels = part["nrcgi_nr_ci"].to_numpy()

        med = pd.Series(rtt).groupby(labels).median()
        observed = float(np.log2(med.max() / med.min()))

        null = np.empty(iterations)
        for i in range(iterations):
            shuffled = rng.permutation(labels)
            m = pd.Series(rtt).groupby(shuffled).median()
            null[i] = np.log2(m.max() / m.min())
        p = float((null >= observed).mean())

        rows.append({"session_key": key, "n": len(part), "cella": len(cells),
                     "megfigyelt_log2": round(observed, 3),
                     "null_median": round(float(np.median(null)), 3),
                     "null_P95": round(float(np.quantile(null, 0.95)), 3),
                     "p": round(p, 4),
                     "max/min": round(float(med.max() / med.min()), 2)})

    table = pd.DataFrame(rows)
    if table.empty:
        print("\n  Nincs olyan munkamenet, amely legalabb 2 cellat lat eleg mintaval.")
        print("  => A cella hatasa munkameneten belul NEM VIZSGALHATO ezen az adaton.")
        return table

    sub("Munkamenetenkent")
    print(table.to_string(index=False))
    sig = int((table["p"] < 0.05).sum())
    print(f"\n  szignifikans (p < 0,05):        {sig} / {len(table)}")
    print(f"  median megfigyelt max/min:      {table['max/min'].median():.2f}x")
    print(f"  median null-hatas (log2):       {table['null_median'].median():.3f}")
    return table


# --------------------------------------------------------------------------
# 4. A tartalomtipus hatasa MUNKAMENETEN BELUL
# --------------------------------------------------------------------------

def within_session_content(s: pd.DataFrame) -> pd.DataFrame:
    header("4. A TARTALOMTIPUS HATASA MUNKAMENETEN BELUL")

    sub("Elozetes: osszefugg-e a tartalomtipus a cella meglete szerint?")
    ct = pd.crosstab(s["tartalom"], s["cella_van"])
    ct.columns = ["cella nincs", "cella van"]
    print(ct.to_string())
    total = ct.to_numpy().sum()
    diag = ct.to_numpy()[0, 1] + ct.to_numpy()[1, 0]
    print(f"\n  A ket valtozo egyutt-jarasa: a tranzakciok "
          f"{max(diag, total - diag) / total * 100:.1f}%-a esik a fo atloba.")
    print("  Ha ez ~100%, a ket valtozo gyakorlatilag UGYANAZ a valtozo,")
    print("  es kulon szegmentalo ertekuk nincs.")

    sub("Parositott osszehasonlitas munkamenetenkent")
    rows = []
    for key, part in s.groupby("session_key", observed=True):
        counts = part["tartalom"].value_counts()
        if len(counts) < 2 or counts.min() < MIN_TYPE_N:
            continue
        med = part.groupby("tartalom", observed=True)["rtt_ms"].median()
        rows.append({"session_key": key, "n": len(part),
                     "n_json": int(counts.get("json", 0)),
                     "n_multipart": int(counts.get("multipart", 0)),
                     "median_json": round(float(med.get("json", np.nan)), 2),
                     "median_multipart": round(float(med.get("multipart", np.nan)), 2),
                     "arany": round(float(med.get("multipart", np.nan)
                                          / med.get("json", np.nan)), 3)})
    table = pd.DataFrame(rows)
    if table.empty:
        print(f"  Nincs olyan munkamenet, ahol mindket tartalomtipusbol van")
        print(f"  legalabb {MIN_TYPE_N} tranzakcio.")
        print("  => A tartalomtipus hatasa munkameneten belul NEM VIZSGALHATO.")
        return table

    print(table.to_string(index=False))
    print(f"\n  munkamenet a vizsgalatban:      {len(table)}")
    print(f"  median arany (multipart/json):  {table['arany'].median():.3f}x")
    if len(table) >= 6:
        from scipy.stats import wilcoxon
        diff = table["median_multipart"] - table["median_json"]
        stat, p = wilcoxon(diff)
        print(f"  Wilcoxon elojeles rang p =      {p:.4g}")
        print(f"  a kulonbseg pozitiv:            "
              f"{int((diff > 0).sum())} / {len(diff)} munkamenetben")
    return table


# --------------------------------------------------------------------------
# 5. Osszegzes
# --------------------------------------------------------------------------

def verdict(cell_table: pd.DataFrame, content_table: pd.DataFrame,
            per_cell: pd.DataFrame, per_session: pd.DataFrame) -> None:
    header("5. OSSZEGZES -- melyik valtozo hordoz uj informaciot?")

    one_session_share = float((per_cell["munkamenet"] == 1).mean())
    multi_cell = int((per_session["cella"] >= 2).sum())

    print("  CELLAAZONOSITO")
    print(f"    - a cellak {one_session_share * 100:.1f}%-a egyetlen munkamenetben lathato")
    print(f"    - {multi_cell} munkamenet lat tobb cellat")
    if cell_table.empty:
        print("    - munkameneten beluli osszehasonlitas: NEM VEGEZHETO EL")
        print("    => A cella ezen az adaton NEM valaszthato el a munkamenettol.")
        print("       Szegmentalo valtozokent hasznalva a csoport valojaban a")
        print("       munkamenet (illetve a keszulek) azonositoja lenne.")
    else:
        # Harom kriterium egyutt dont, nem csak a szignifikans esetek szama:
        # lefedettseg (hany munkameneten vizsgalhato egyaltalan), hatasmeret,
        # es az, hogy a cellak mennyire kototten tartoznak egy munkamenethez.
        sig = int((cell_table["p"] < 0.05).sum())
        med_effect = float(cell_table["max/min"].median())
        coverage = len(cell_table) / max(len(per_session), 1)
        print(f"    - munkameneten belul vizsgalhato: {len(cell_table)} munkamenet "
              f"({coverage * 100:.0f}% a cellat latokbol)")
        print(f"    - ebbol szignifikans:             {sig} / {len(cell_table)}")
        print(f"    - median hatasmeret (max/min):    {med_effect:.2f}x")
        if sig > len(cell_table) / 2 and med_effect >= 1.5 and one_session_share < 0.5:
            print("    => A cella munkameneten belul is szamit: valodi valtozo.")
        else:
            print("    => RESZBEN valodi, de tulnyomoreszt munkamenet-proxy.")
            print("       A cellak nagy resze egyetlen munkamenethez tartozik, es")
            print("       ahol merheto, ott a hatas kicsi. Csoportdefinicioba emelve")
            print("       foleg a munkamenet identitasat kodolna.")

    print("\n  TARTALOMTIPUS")
    if content_table.empty:
        print("    - munkameneten beluli osszehasonlitas: NEM VEGEZHETO EL")
        print("    => A tartalomtipus sem valaszthato el a munkamenettol.")
    else:
        print(f"    - {len(content_table)} munkamenetben mindket tipus eleg mintaval")
        print(f"    - median arany: {content_table['arany'].median():.2f}x")
        pos = int((content_table["median_multipart"]
                   > content_table["median_json"]).sum())
        if pos in (0, len(content_table)):
            print(f"    - az irany mind a {len(content_table)} munkamenetben azonos")
            print("    => A tartalomtipus munkameneten belul is szamit: VALODI,")
            print("       munkamenettol fuggetlen szegmentalo valtozo.")
        else:
            print(f"    - az irany {pos} / {len(content_table)} munkamenetben pozitiv")
            print("    => Az irany nem konzisztens; ovatosan kezelendo.")

    sub("Kovetkezmeny a 6. fazisra (javitas NELKUL)")
    print("  Csak az a valtozo emelheto a csoportdefinicioba, amelyik")
    print("  munkameneten BELUL is magyaraz. Amelyik nem, az a munkamenet")
    print("  identitasat kodolna -- az pedig nem kuszob, hanem tanulas a")
    print("  konkret munkamenetre, es uj adaton nem altalanosithato.")


# --------------------------------------------------------------------------
# Abra
# --------------------------------------------------------------------------

def figures(s: pd.DataFrame, cell_table: pd.DataFrame,
            content_table: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    # (a) cella-medianok azokban a munkamenetekben, ahol tobb cella is merheto
    with_cell = s[s["cella_van"]]
    labels = []
    ypos = 0
    for key, part in with_cell.groupby("session_key", observed=True):
        counts = part["nrcgi_nr_ci"].value_counts()
        cells = counts[counts >= MIN_CELL_N].index
        if len(cells) < 2:          # egy cellaval nincs munkameneten beluli szoras
            continue
        med = part[part["nrcgi_nr_ci"].isin(cells)].groupby(
            "nrcgi_nr_ci", observed=True)["rtt_ms"].median().sort_values()
        axes[0].plot([med.min(), med.max()], [ypos, ypos], "-",
                     color="#9aa8b8", lw=1.2, zorder=1)
        axes[0].scatter(med.values, [ypos] * len(med), s=34, alpha=0.9,
                        color="#1f4e79", zorder=2)
        labels.append(f"{key.split('|')[0][:6]}..|{key.split('|')[1]}"
                      f"|{key.split('|')[2]}  ({len(med)} cella, "
                      f"{med.max() / med.min():.2f}x)")
        ypos += 1
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].set_xlabel("cellankenti median RTT (ms)")
    axes[0].set_title(f"Cella-medianok munkameneten belul\n"
                      f"(csak >= 2 merheto cella, cellankent >= {MIN_CELL_N} tranzakcio)")
    axes[0].margins(y=0.12)

    # (b) tartalomtipus parositott abra
    if not content_table.empty:
        for _, r in content_table.iterrows():
            axes[1].plot([0, 1], [r["median_json"], r["median_multipart"]],
                         "o-", color="#c62828", alpha=0.7, ms=5)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["json", "multipart (N2)"])
        axes[1].set_ylabel("median RTT (ms)")
        axes[1].set_title("Tartalomtipus munkameneten belul\n"
                          "(egy vonal = egy munkamenet)")
    else:
        axes[1].text(0.5, 0.5, "Nincs olyan munkamenet, ahol\nmindket tartalomtipus "
                     f"eleg mintaval\nszerepel (>= {MIN_TYPE_N})",
                     ha="center", va="center", fontsize=10, color="#c62828")
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        axes[1].set_title("Tartalomtipus munkameneten belul")

    fig.suptitle("10  A cella es a tartalomtipus: valodi valtozo vagy "
                 "munkamenet-proxy?", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, "10_cella_konfundalas.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def run(min_len: int, iterations: int, plot: bool) -> None:
    s = build(min_len)
    per_cell = describe_cells(s)
    per_session = mobility(s)
    cell_table = within_session_cell(s, iterations)
    content_table = within_session_content(s)
    verdict(cell_table, content_table, per_cell, per_session)
    if plot:
        figures(s, cell_table, content_table)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-len", type=int, default=100,
                    help="ettol a hossztol szamit tartos (B) munkamenetnek")
    ap.add_argument("--iterations", type=int, default=300,
                    help="permutaciok szama a 3. pontban")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        run(args.min_len, args.iterations, plot=not args.no_plot)
    text = buffer.getvalue()

    out = REPORT_DIR / REPORT_NAME
    out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print(f"\n  [riport] {out}")


if __name__ == "__main__":
    main()
