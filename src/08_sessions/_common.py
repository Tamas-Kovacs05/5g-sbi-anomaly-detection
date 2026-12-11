"""
Kozos epitokovek a munkamenet-szintu elemzeshez (08_sessions csomag).

Tartalom:
  - eleresi utak es kimeneti konyvtarak
  - uzenet szint -> TRANZAKCIO szint osszevonas (1 sor = 1 CDR)
  - muvelettipus-osztalyozas (create / modify / release / retrieve /
    n1n2 / assign_ebi / notify / unknown)
  - IMSI + PDU Session ID kinyerese a path-bol, a Location fejlecbol es a
    strukturalt mezokbol
  - csoportszintu (path + muvelet) IQR kuszob -- a 2. fazis anomalia-jelolese,
    amire a 4. es 6. fazis epul
  - kozos kiirasi segedfuggvenyek (a repo tobbi scriptjenek stilusaban)

A modul onmagaban nem futtathato, a fazis-scriptek importaljak.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Utak
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET = ROOT / "data" / "interim" / "sbi_full.parquet"
PROCESSED_DIR = ROOT / "data" / "processed"
SESSIONS_PARQUET = PROCESSED_DIR / "sessions.parquet"
TRANSACTIONS_PARQUET = PROCESSED_DIR / "sbi_full_with_session.parquet"
REPORT_DIR = ROOT / "reports" / "08_sessions"
FIGURE_DIR = REPORT_DIR / "figures"

LINE = "=" * 78
SUB = "-" * 78


def header(title: str) -> None:
    print(f"\n{LINE}\n{title}\n{LINE}")


def sub(title: str) -> None:
    print(f"\n{title}\n{SUB}")


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def savefig(fig, name: str) -> Path:
    """Abra mentese a reports/08_sessions/figures ala."""
    ensure_dirs()
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"  [abra] {path.relative_to(ROOT)}")
    return path


def describe(series: pd.Series, name: str = "") -> str:
    """Egysoros osszefoglalo: n / min / median / P90 / P99 / max."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return f"{name}: nincs adat"
    return (f"{name}n={len(s):,}  min={s.min():,.3f}  median={s.median():,.3f}  "
            f"P90={s.quantile(0.9):,.3f}  P99={s.quantile(0.99):,.3f}  max={s.max():,.3f}")


# --------------------------------------------------------------------------
# Uzenet szint -> tranzakcio szint
# --------------------------------------------------------------------------

MSG_COLUMNS = [
    "cdr_id", "message_id", "start_time", "end_time", "duration_ms",
    "transaction", "transaction_opening_reason_label",
    "transaction_closing_reason_label", "number_of_stored_messages",
    "http2_path", "path_normalized", "http2_method", "http2_status_code",
    "http2_location", "pdu_session_id", "pod_id", "cluster_id",
    "source_nf_type", "destination_nf_type", "imsi_hash", "dnn", "date_time",
    "nas_sm_message_type_label", "5gsm_cause_label",
]

# NAS SM uzenettipusok, amik a munkamenet eletciklusat jelolik
NAS_START = {"PDU session establishment request", "PDU session establishment accept"}
NAS_END = {"PDU session release command", "PDU session release complete",
           "PDU session release request"}

# path_normalized -> muvelettipus
_OP_BY_PATH = {
    "/nsmf-pdusession/v1/sm-contexts": "create",
    "/nsmf-pdusession/v1/sm-contexts/{id}/modify": "modify",
    "/nsmf-pdusession/v1/sm-contexts/{id}/release": "release",
    "/nsmf-pdusession/v1/sm-contexts/{id}/retrieve": "retrieve",
    "/namf-comm/v1/ue-contexts/{id}/n1-n2-messages": "n1n2",
    "/namf-comm/v1/ue-contexts/{id}/assign-ebi": "assign_ebi",
}

_RE_SMCTX = re.compile(r"/sm-contexts/(\d+)-(\d+)")
_RE_NOTIFY_PSI = re.compile(r"/pduSessionId-(\d+)")


def load_transactions(parquet_path: Path | str = DEFAULT_PARQUET,
                      verbose: bool = True) -> pd.DataFrame:
    """Uzenet szintu Parquet -> tranzakcio (CDR) szintu tabla.

    A kereses (message_id == 1) es a valasz (message_id == 2) mezoi egy sorba
    kerulnek. A visszaadott tabla indexe cdr_id.
    """
    msg = pd.read_parquet(parquet_path, columns=MSG_COLUMNS)

    cdr_level = ["cdr_id", "start_time", "end_time", "duration_ms", "transaction",
                 "transaction_opening_reason_label", "transaction_closing_reason_label",
                 "number_of_stored_messages"]
    tx = msg.drop_duplicates("cdr_id")[cdr_level].set_index("cdr_id").copy()
    tx = tx.rename(columns={"duration_ms": "rtt_ms",
                            "transaction_opening_reason_label": "opening_reason",
                            "transaction_closing_reason_label": "closing_reason",
                            "number_of_stored_messages": "n_messages"})

    req = msg[msg["message_id"] == 1].drop_duplicates("cdr_id").set_index("cdr_id")
    rsp = msg[msg["message_id"] == 2].drop_duplicates("cdr_id").set_index("cdr_id")

    tx["path"] = req["path_normalized"].astype("object")
    tx["path_raw"] = req["http2_path"].astype("object")
    tx["method"] = req["http2_method"].astype("object")
    tx["status_code"] = rsp["http2_status_code"].astype("object")
    tx["req_pod"] = req["pod_id"].astype("object")
    tx["resp_pod"] = rsp["pod_id"].astype("object")
    tx["src_nf"] = req["source_nf_type"].astype("object")
    tx["dst_nf"] = req["destination_nf_type"].astype("object")
    tx["dnn"] = req["dnn"].fillna(rsp["dnn"]).astype("object")
    tx["location"] = rsp["http2_location"].astype("object")
    tx["imsi_hash"] = req["imsi_hash"].fillna(rsp["imsi_hash"]).astype("object")
    tx["has_response"] = rsp["message_id"].reindex(tx.index).notna()
    tx["nas_type"] = req["nas_sm_message_type_label"].fillna(
        rsp["nas_sm_message_type_label"]).astype("object")
    tx["sm_cause"] = req["5gsm_cause_label"].fillna(rsp["5gsm_cause_label"]).astype("object")

    # --- muvelettipus ---
    path = tx["path"].astype("string")
    op = path.map(_OP_BY_PATH)
    op = op.mask(path.str.startswith("/sm-status-notify", na=False), "notify")
    op = op.mask(path.str.startswith("/nsmf-pdusession/v1/notify-n1n2fail", na=False), "notify")
    tx["op"] = op.fillna("unknown").astype("object")

    # --- PDU Session ID: path -> Location -> strukturalt mezo ---
    path_raw = tx["path_raw"].astype("string").fillna("")
    loc = tx["location"].astype("string").fillna("")

    sm_path = path_raw.str.extract(_RE_SMCTX)
    sm_loc = loc.str.extract(_RE_SMCTX)
    notify_psi = path_raw.str.extract(_RE_NOTIFY_PSI)[0]

    psi_col = req["pdu_session_id"].fillna(rsp["pdu_session_id"])
    psi_col = psi_col.reindex(tx.index)

    tx["imsi_from_path"] = sm_path[0].fillna(sm_loc[0]).astype("object")
    tx["psi_from_path"] = pd.to_numeric(sm_path[1].fillna(sm_loc[1]).fillna(notify_psi),
                                        errors="coerce")
    tx["psi_from_field"] = pd.to_numeric(psi_col, errors="coerce")
    tx["psi"] = tx["psi_from_path"].fillna(tx["psi_from_field"])

    # a kulcs forrasa -- a 0.1 kereszt-ellenorzeshez
    src = pd.Series("nincs", index=tx.index, dtype="object")
    src = src.mask(tx["psi_from_field"].notna(), "mezo")
    src = src.mask(tx["psi_from_path"].notna(), "path")
    src = src.mask(tx["psi_from_path"].notna() & tx["psi_from_field"].notna(), "path+mezo")
    tx["psi_source"] = src

    # --- eletciklus-jelolok ---
    # A HTTP `release` vegpont ritka (70 db), a valodi lezarast a NAS uzenetek
    # jelolik: release command (n1-n2-messages) -> release complete (modify).
    nas = tx["nas_type"].astype("string")
    tx["is_create_ok"] = (tx["op"] == "create") & (tx["status_code"].astype("object") == "201")
    tx["is_release_marker"] = nas.isin(NAS_END).fillna(False) | (tx["op"] == "release")
    tx["is_nas_start"] = nas.isin(NAS_START).fillna(False)

    tx = tx.sort_values("start_time")

    if verbose:
        print(f"Betoltve: {len(msg):,} uzenet -> {len(tx):,} tranzakcio "
              f"({(~tx['has_response']).sum()} valasz nelkul)")
        print(f"Idoszak:  {tx['start_time'].min()}  ..  {tx['start_time'].max()}")
    return tx


# --------------------------------------------------------------------------
# Replicaset a pod nevbol
# --------------------------------------------------------------------------

_RE_POD = re.compile(r"^(?P<deploy>.+?)-(?P<rs>[0-9a-f]{6,10})-(?P<suffix>[0-9a-z]{5})$")


def pod_to_replicaset(pod: object) -> object:
    """valtozat-1-pod1 -> valtozat-1"""
    if not isinstance(pod, str):
        return None
    m = _RE_POD.match(pod)
    if not m:
        return pod
    return f"{m.group('deploy')}-{m.group('rs')}"


# --------------------------------------------------------------------------
# Csoportszintu IQR kuszob (a 2. fazis anomalia-jelolese)
# --------------------------------------------------------------------------

GROUP_COLS = ["path", "op", "method"]


def add_group_iqr_flags(tx: pd.DataFrame, k: float = 1.5,
                        min_group: int = 30) -> pd.DataFrame:
    """`is_anomaly_abs` oszlop: rtt > Q3 + k*IQR a (path, op, method) csoporton belul.

    Ez a korabbi (onlab) csoportos IQR kuszob ujraszamolasa -- a 4. es 6. fazis
    ehhez hasonlitja a munkamenet-alapu szabalyokat. A kis (min_group alatti)
    csoportok a globalis kuszobre esnek vissza.
    """
    out = tx.copy()
    grp = out.groupby(GROUP_COLS, dropna=False, observed=True)["rtt_ms"]

    q1 = grp.transform(lambda s: s.quantile(0.25))
    q3 = grp.transform(lambda s: s.quantile(0.75))
    n = grp.transform("size")

    g_q1, g_q3 = out["rtt_ms"].quantile([0.25, 0.75])
    thr = q3 + k * (q3 - q1)
    thr_global = g_q3 + k * (g_q3 - g_q1)
    thr = thr.where(n >= min_group, thr_global)

    out["group_iqr_threshold"] = thr
    out["is_anomaly_abs"] = out["rtt_ms"] > thr
    out["threshold_global"] = thr_global
    out["is_anomaly_global"] = out["rtt_ms"] > thr_global
    return out


# --------------------------------------------------------------------------
# Betoltes a mar felepitett munkamenet-tablakbol
# --------------------------------------------------------------------------

def load_built(require: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A session_builder / session_features altal kiirt ket tablat tolti be."""
    if not TRANSACTIONS_PARQUET.exists() or not SESSIONS_PARQUET.exists():
        if require:
            sys.exit("Hianyzo bemenet. Futtasd eloszor: "
                     "python src/08_sessions/session_features.py")
        return pd.DataFrame(), pd.DataFrame()
    tx = pd.read_parquet(TRANSACTIONS_PARQUET)
    sess = pd.read_parquet(SESSIONS_PARQUET)
    print(f"Betoltve: {len(tx):,} tranzakcio, {len(sess):,} munkamenet")
    return tx, sess


# --------------------------------------------------------------------------
# Statisztikai segedek
# --------------------------------------------------------------------------

def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta hatasmeret, rangsor alapu (nagy mintara is gyors)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    from scipy.stats import rankdata
    both = np.concatenate([a, b])
    ranks = rankdata(both)
    r_a = ranks[:len(a)].sum()
    # Mann-Whitney U -> Cliff's delta
    u_a = r_a - len(a) * (len(a) + 1) / 2
    return float(2 * u_a / (len(a) * len(b)) - 1)


def bootstrap_ci(values: np.ndarray, stat=np.median, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentilis bootstrap konfidenciaintervallum."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = stat(values[idx], axis=1)
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))
