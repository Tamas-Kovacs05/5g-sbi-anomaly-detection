"""
sbi100k_parsed_v2.json  ->  data/interim/sbi_full.parquet

- A JSON-t STREAMELVE olvassa (soha nincs egeszben a memoriaban), kotegenkent
  ir Parquet row group-okat.
- Az IMSI / IMEISV / MSISDN mezoket a konverzio KOZBEN anonimizalja: sozott
  SHA-256, elso 16 hex jegy. Az eredeti mezok nem kerulnek a Parquetbe.
- A so a config/salt.txt fajlbol jon (a .gitignore-ban van). Ha nem letezik,
  a script egyszer legeneralja -- utana MAR NEM valtoztatja, kulonben a
  hash-ek nem lennenek osszefuzhetok a korabbi kimenetekkel.

Granularitas: 1 sor = 1 HTTP/2 uzenet, a CDR szintu mezok denormalizalva.
(A kert kategorikus mezok reszben CDR-, reszben message-szintuek.)

Hasznalat:
    python json_to_parquet.py
    python json_to_parquet.py -i sbi100k_parsed_v2.json -o data/interim/sbi_full.parquet
    python json_to_parquet.py --limit 2000        # smoke teszt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdr_parser import flatten_record

DEFAULT_INPUT = "sbi100k_parsed_v2.json"
DEFAULT_OUTPUT = "data/interim/sbi_full.parquet"
SALT_FILE = Path("config/salt.txt")

# Anonimizalando mezok. A msisdn_derived ugyanaz a szemelyes azonosito, ezert
# az is hash-elendo.
PII_FIELDS = ("imsi", "imeisv", "msisdn", "msisdn_derived")

# A feladatban kert kategorikus mezok -> a v2 semaban tenylegesen igy hivjak.
# (A kert nevek a REGI parser semajabol valok; az alias feloldja a kulonbseget.)
CATEGORICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "http_path": ("http_path", "http2_path"),
    "path_normalized": ("path_normalized",),
    "http_method": ("http_method", "http2_method"),
    "status_code": ("status_code", "http_status_code", "http2_status_code"),
    "pod_id": ("pod_id",),
    "source_nf_type": ("source_nf_type",),
    "destination_nf_type": ("destination_nf_type",),
    "interface": ("interface",),
}

# Nyers, 0,1 us felbontasu idobelyeg-stringek -> datetime64[ns] oszlopok.
# A ns felbontas pontosan abrazolja a 100 ns-os forrast, tehat ez a konverzio
# az egyetlen pont, ahol NEM vesztunk pontossagot.
TIMESTAMP_SOURCES = {
    "start_time": "start_date_time",
    "end_time": "end_date_time",
    "date_time": "date_time",
}

RAW_TS_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})\s+(\d{2}):(\d{2}):(\d{2})\.([\d']+)$")
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                     r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
LONG_ID_RE = re.compile(r"\d{5,}")


# --------------------------------------------------------------------------
# So + hash
# --------------------------------------------------------------------------

def load_or_create_salt(path: Path = SALT_FILE) -> str:
    if path.exists():
        salt = path.read_text(encoding="utf-8").strip()
        if not salt:
            raise ValueError(f"A so fajl ures: {path}")
        print(f"So betoltve: {path}")
        return salt

    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(32)
    path.write_text(salt + "\n", encoding="utf-8")
    print(f"[!] Uj so generalva: {path}")
    print("    Ezt a fajlt orizd meg es NE tedd verziokezelesbe -- ha elvesz vagy")
    print("    ujragenerálódik, a korabbi hash-ekkel nem lesz osszefuzheto az adat.")
    return salt


class Hasher:
    """Determinisztikus sozott SHA-256, cache-elve (keves egyedi ertek van)."""

    def __init__(self, salt: str, length: int = 16):
        self._salt = salt.encode("utf-8")
        self._length = length
        self._cache: dict[str, str] = {}

    def __call__(self, value: Any) -> str | None:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        text = str(value)
        cached = self._cache.get(text)
        if cached is None:
            cached = hashlib.sha256(self._salt + text.encode("utf-8")).hexdigest()[:self._length]
            self._cache[text] = cached
        return cached

    @property
    def distinct(self) -> int:
        return len(self._cache)


# --------------------------------------------------------------------------
# Streamelo JSON olvaso
# --------------------------------------------------------------------------

def stream_json_array(path: Path, chunk_size: int = 1 << 20) -> Iterator[dict]:
    """JSON tomb elemeit adja vissza egyesevel, a fajl beolvasasa nelkul.

    Nem tamaszkodik a formazasra (tomor es indentalt JSON-nal is mukodik):
    a puffert a JSONDecoder.raw_decode-dal fogyasztja.
    """
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as handle:
        buffer = handle.read(chunk_size).lstrip()
        if not buffer.startswith("["):
            raise ValueError("A bemenet nem JSON tomb")
        buffer = buffer[1:]

        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                return
            if not buffer:
                more = handle.read(chunk_size)
                if not more:
                    return
                buffer += more
                continue
            try:
                obj, index = decoder.raw_decode(buffer)
            except ValueError:
                more = handle.read(chunk_size)
                if not more:
                    raise ValueError("Csonka JSON: a fajl vege elott elfogyott a rekord")
                buffer += more
                continue
            yield obj
            buffer = buffer[index:]


# --------------------------------------------------------------------------
# Sor-szintu transzformaciok
# --------------------------------------------------------------------------

def normalize_path(path: Any) -> str | None:
    """A HTTP2 path-bol kiveszi az azonositokat: '/sm-contexts/<IMSI>-2/modify'
    -> '/sm-contexts/{id}/modify'.

    Ez nem szepitesi kerdes: a nyers path a TELJES elofizetoi azonositot
    tartalmazza, tehat az IMSI hash-eles onmagaban nem anonimizalna az adatot.
    """
    if not isinstance(path, str):
        return None
    parts = []
    for segment in path.split("/"):
        if not segment:
            parts.append(segment)
        elif UUID_RE.match(segment):
            parts.append("{uuid}")
        elif LONG_ID_RE.search(segment):
            parts.append("{id}")
        else:
            parts.append(segment)
    return "/".join(parts)


def nf_type(identifier: Any) -> str | None:
    """'AMF-26d9573b-402e-...' -> 'AMF'."""
    if not isinstance(identifier, str):
        return None
    return identifier.split("-", 1)[0] if "-" in identifier else identifier


def build_row(cdr_row: dict, msg_row: dict, hasher: Hasher) -> dict:
    """Egy message sor: CDR mezok + message mezok, anonimizalva es kiegeszitve."""
    row = {**cdr_row, **msg_row}

    # 1) Anonimizalas -- az eredeti mezo helyere <nev>_hash kerul.
    for field in PII_FIELDS:
        if field in row:
            row[f"{field}_hash"] = hasher(row.pop(field))

    # 2) Szarmaztatott mezok, amiket a feladat kategorikuskent var, de a
    #    v2 semaban nem leteznek.
    row["source_nf_type"] = nf_type(row.get("source_id"))
    row["destination_nf_type"] = nf_type(row.get("destination_id"))
    for key in ("http2_path", "http_path"):
        if key in row:
            row["path_normalized"] = normalize_path(row[key])
            break

    return row


def to_datetime64(series: pd.Series) -> pd.Series:
    """'2025.07.15 08:00:01.002'414'5' -> datetime64[ns], teljes 0,1 us pontossaggal.

    A 7 jegyu tort resz 100 ns-os egysegekben van, amit a ns felbontasu
    datetime64 pontosan abrazol -- itt nem csonkolunk.
    """
    def convert(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        match = RAW_TS_RE.match(value.strip())
        if match:
            y, mo, d, h, mi, s, frac = match.groups()
            nanos = (frac.replace("'", "") + "000000000")[:9]
            return f"{y}-{mo}-{d}T{h}:{mi}:{s}.{nanos}"
        return value          # mar ISO alaku (pl. a v2 tipizalt start_time)

    return pd.to_datetime(series.map(convert), format="ISO8601", errors="coerce")


# --------------------------------------------------------------------------
# Kotegek -> DataFrame
# --------------------------------------------------------------------------

def build_arrow_schema(dtype_plan: dict[str, str]) -> pa.Schema:
    """Explicit Arrow sema a tipustervbol.

    Nem az elso kotegbol kovetkeztetunk: a pandas kategoria kodjai kotegenkent
    mas szelessegunek adodnanak (int8 -> int32), amit a rogzitett sema nem tur.
    """
    arrow_types = {
        "category": pa.dictionary(pa.int32(), pa.string()),
        "datetime64[ns]": pa.timestamp("ns"),
        "float64": pa.float64(),
        "Int64": pa.int64(),
        "string": pa.string(),
    }
    return pa.schema([pa.field(name, arrow_types[plan]) for name, plan in dtype_plan.items()])


def resolve_categoricals(columns: list[str]) -> dict[str, str]:
    """Kert kategorikus nev -> tenyleges oszlopnev (csak a letezokre)."""
    resolved = {}
    for requested, candidates in CATEGORICAL_ALIASES.items():
        for candidate in candidates:
            if candidate in columns:
                resolved[requested] = candidate
                break
    return resolved


def prepare_batch(rows: list[dict], dtype_plan: dict[str, str]) -> pd.DataFrame:
    """Koteg -> DataFrame a KOTEGTOL FUGGETLEN, elore rogzitett dtype-okkal.

    A dtype-ot nem szabad kotegenkent kikovetkeztetni: van olyan oszlop, ami
    egy adott kotegben csak null (float64-nek latszana), masikban string --
    ilyenkor a Parquet sema koteghatarnal eltorne.
    """
    df = pd.DataFrame(rows).reindex(columns=list(dtype_plan))

    for target, source in TIMESTAMP_SOURCES.items():
        if source in df.columns:
            df[target] = to_datetime64(df[source])

    for column, plan in dtype_plan.items():
        if plan == "datetime64[ns]":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        elif plan == "category":
            df[column] = df[column].astype("string").astype("category")
        elif plan == "float64":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
        elif plan == "Int64":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
        else:
            df[column] = df[column].astype("string")

    return df


def discover_schema(input_path: Path, limit: int | None) -> tuple[list[str], dict[str, str]]:
    """1. menet: oszlopnevek ES a hozzajuk tartozo dtype osszegyujtese.

    Egy koteg alapjan nem lehet semat rogziteni: van olyan mezo, ami a
    185 ezer uzenetbol csak par tucatban fordul elo.
    """
    columns: dict[str, set] = {}
    records = 0
    for record in stream_json_array(input_path):
        cdr_row, msg_rows = flatten_record(record)
        for msg_row in msg_rows:
            for key, value in {**cdr_row, **msg_row}.items():
                kinds = columns.setdefault(key, set())
                if value is not None and "str" not in kinds:
                    kinds.add("str" if isinstance(value, str)
                              else "int" if isinstance(value, int) and not isinstance(value, bool)
                              else "float" if isinstance(value, float)
                              else "str")
        records += 1
        if limit and records >= limit:
            break

    # PII mezok atnevezese, szarmaztatott es tipizalt oszlopok felvetele
    for field in PII_FIELDS:
        if field in columns:
            columns.pop(field)
            columns[f"{field}_hash"] = {"str"}
    for derived in ("source_nf_type", "destination_nf_type", "path_normalized"):
        columns.setdefault(derived, {"str"})

    plan: dict[str, str] = {}
    for name, kinds in columns.items():
        if name == "duration_ms":
            plan[name] = "float64"
        elif kinds == {"int"}:
            plan[name] = "Int64"
        elif kinds and kinds <= {"int", "float"}:
            plan[name] = "float64"
        else:
            plan[name] = "string"

    for target in TIMESTAMP_SOURCES:
        plan[target] = "datetime64[ns]"

    return list(plan), plan


def convert(input_path: Path, output_path: Path, *, limit: int | None = None,
            batch_size: int = 25_000, compression: str = "snappy") -> dict:
    started = time.time()
    salt = load_or_create_salt()
    hasher = Hasher(salt)

    print(f"\n1/2  Sema felderitese ({input_path.name}) ...")
    columns, dtype_plan = discover_schema(input_path, limit)
    categorical_map = resolve_categoricals(columns)
    categorical_cols = set(categorical_map.values())
    for column in categorical_cols:
        dtype_plan[column] = "category"
    print(f"     {len(columns)} oszlop, ebbol kategorikus: {len(categorical_cols)}")

    print(f"2/2  Konverzio ...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = build_arrow_schema(dtype_plan)
    writer = pq.ParquetWriter(output_path, schema, compression=compression)
    buffer: list[dict] = []
    cdr_count = msg_count = 0

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        frame = prepare_batch(buffer, dtype_plan)
        table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
        writer.write_table(table)
        buffer = []

    try:
        for record in stream_json_array(input_path):
            cdr_row, msg_rows = flatten_record(record)
            for msg_row in msg_rows:
                buffer.append(build_row(cdr_row, msg_row, hasher))
                msg_count += 1
            cdr_count += 1
            if len(buffer) >= batch_size:
                flush()
            if limit and cdr_count >= limit:
                break
        flush()
    finally:
        writer.close()

    elapsed = time.time() - started
    json_size = input_path.stat().st_size
    parquet_size = output_path.stat().st_size

    print(f"\nKesz {elapsed:.1f} mp alatt")
    print(f"  CDR:            {cdr_count:,}")
    print(f"  Message (sor):  {msg_count:,}")
    print(f"  Oszlop:         {len(columns)}")
    print(f"  Anonimizalt mezo: {', '.join(f + '_hash' for f in PII_FIELDS if f + '_hash' in columns)}")
    print(f"  Egyedi hash-elt ertek: {hasher.distinct}")
    print(f"  JSON:    {json_size / 1024**2:>9,.1f} MB")
    print(f"  Parquet: {parquet_size / 1024**2:>9,.1f} MB  "
          f"({json_size / parquet_size:.1f}x kisebb)")
    print(f"  Kimenet: {output_path}")

    print("\n  Kategorikus mezok (kert nev -> tenyleges oszlop):")
    for requested, actual in CATEGORICAL_ALIASES.items():
        target = categorical_map.get(requested)
        mark = "OK " if target else "-- "
        note = target if target else "nincs ilyen mezo az adatban"
        print(f"    {mark}{requested:<22} -> {note}")

    return {"cdr": cdr_count, "messages": msg_count, "columns": len(columns),
            "json_bytes": json_size, "parquet_bytes": parquet_size}


def main() -> None:
    ap = argparse.ArgumentParser(description="CDR JSON -> anonimizalt Parquet")
    ap.add_argument("-i", "--input", default=DEFAULT_INPUT)
    ap.add_argument("-o", "--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--limit", type=int, help="csak az elso N CDR (teszthez)")
    ap.add_argument("--batch-size", type=int, default=25_000)
    ap.add_argument("--compression", default="snappy",
                    choices=["snappy", "zstd", "gzip", "none"])
    args = ap.parse_args()

    convert(Path(args.input), Path(args.output), limit=args.limit,
            batch_size=args.batch_size, compression=args.compression)


if __name__ == "__main__":
    main()
