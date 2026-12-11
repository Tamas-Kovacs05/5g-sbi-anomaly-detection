"""
Struktura-vezerelt 5G SBI CDR parser.

Nem hardcode-olt mezolistaval dolgozik: a raw fajl behuzas-alapu szerkezetet
koveti, igy minden `kulcs = ertek` sor es minden beagyazott blokk (`NRCGI:`,
`TAI:`, `Transport Layer Information:` stb.) bekerul a kimenetbe -- azok is,
amiket a fejlesztes idejen nem ismertunk.

Amit NEM ismer fel, azt nem dobja el csendben: szamolja es maszkolt formaban
jelenti a `--report` kimenetben, igy ellenorizheto, hogy tenylegesen minden
sor feldolgozasra kerult-e.

Hasznalat:
    python cdr_parser.py sbi20k.txt -o sbi20k_parsed_v2.json --report
    python cdr_parser.py sbi100k.txt -o sbi100k_parsed_v2.json --report --compact
    python cdr_parser.py sbi20k.txt -o out.json --limit 100        # smoke teszt

Notebookbol:
    from cdr_parser import parse_file, ParseStats
    stats = parse_file("sbi20k.txt", "sbi20k_parsed_v2.json")
    stats.print_report()
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# --------------------------------------------------------------------------
# Sor-szintu mintak
# --------------------------------------------------------------------------

CDR_HEADER_RE = re.compile(r"^CDR\s*#(\d+):$")
MSG_HEADER_RE = re.compile(r"^Message\s*#(\d+):$")
KV_RE = re.compile(r"^(.+?)\s*=\s*(.*)$")       # non-greedy: az ELSO '=' valaszt
GROUP_RE = re.compile(r"^([^=]+):$")            # beagyazott blokk fejlec

# "2025.07.15 08:00:01.002'414'5  =  #1 + 00:00:00.008'642'4"
RELATIVE_RE = re.compile(r"^(.*?)\s{2,}=\s{2,}(#\d+.*)$")
REL_REF_RE = re.compile(r"^#(\d+)(?:\s*\+\s*(.+))?$")

QUOTED_RE = re.compile(r'^"([^"]*)"\s*(.*)$')   # "216"  Hungary
LABEL_SPLIT_RE = re.compile(r"^(\S+)\s{2,}(.+)$")  # 33  SBI  /  <FC8<  <azonosito>
INT_RE = re.compile(r"^-?\d+$")

TS_RE = re.compile(
    r"^(\d{4})\.(\d{2})\.(\d{2})\s+(\d{2}):(\d{2}):(\d{2})\.([\d']+)$"
)
DURATION_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.([\d']+)$")

# Ennel tobb szamjegyu egesz mar nem fer el veszteseg nelkul float64-ben
# (pandas / JSON kerekitene), ezert stringkent tartjuk meg.
MAX_SAFE_INT_DIGITS = 15

# Azonositok, amiket SOSEM tipizalunk szamma. A Transaction ID hossza rekordonkent
# valtozik: a rovidebbek int-te, a 15 jegynel hosszabbak stringge valnanak, ami
# vegyes tipusu oszlopot adna pandasban. Azonositokent stringkent kezeljuk.
STRING_KEYS = {"transaction_id"}

# Ezeknel a kulcsoknal a "ertek  cimke" split nem code/label szemantikaju.
SPLIT_FIELD_NAMES: dict[str, tuple[str, str]] = {
    "link": ("direction", "name"),
}

# A generikus fabol szarmaztatott, elemzeshez keszre tipizalt mezok.
# Szandekosan ugyanaz a 4 kulcsnev, mint a regi parser kimeneteben.
TYPED_SOURCES = {
    "start_time": "start_date_time",
    "end_time": "end_date_time",
    "duration_ms": "total_duration",
}


# --------------------------------------------------------------------------
# Kulcs- es ertek-normalizalas
# --------------------------------------------------------------------------

def normalize_key(raw: str) -> str:
    """'HTTP2 Stream ID' -> 'http2_stream_id', 'MSISDN (derived)' -> 'msisdn_derived'."""
    key = re.sub(r"[^0-9a-zA-Z]+", "_", raw.strip()).strip("_").lower()
    return key or "_empty"


def coerce_scalar(text: str, key: str = "") -> Any:
    """Csak azt tipizalja, ami egyertelmuen szam. Hex, IP, timestamp string marad."""
    if key in STRING_KEYS:
        return text
    if INT_RE.match(text) and len(text.lstrip("-")) <= MAX_SAFE_INT_DIGITS:
        return int(text)
    return text


def parse_value(key: str, text: str, keep_raw: bool = True) -> Any:
    """Egy ertek-string strukturalt reprezentacioja. Semmit nem dob el."""
    if text == "":
        return None

    # 1) Relativ idobelyeg-utotag:  "<ts>  =  #1 + <offset>"
    rel = RELATIVE_RE.match(text)
    if rel:
        out: dict[str, Any] = {"value": rel.group(1).strip()}
        ref = REL_REF_RE.match(rel.group(2).strip())
        if ref:
            out["relative_to_message"] = int(ref.group(1))
            if ref.group(2):
                out["relative_offset"] = ref.group(2).strip()
        else:
            out["relative"] = rel.group(2).strip()
        if keep_raw:
            out["raw"] = text
        return out

    # 2) Idezojeles ertek, opcionalis kiiro cimkevel:  "216"  Hungary
    quoted = QUOTED_RE.match(text)
    if quoted:
        value = quoted.group(1)          # idezojeles -> mindig string marad
        label = quoted.group(2).strip()
        if not label:
            return value
        out = {"value": value, "label": label}
        if keep_raw:
            out["raw"] = text
        return out

    # 3) "<ertek>  <cimke>" split (min. 2 szokoz):  33  SBI  /  11  N11
    split = LABEL_SPLIT_RE.match(text)
    if split:
        first_name, second_name = SPLIT_FIELD_NAMES.get(key, ("code", "label"))
        out = {
            first_name: coerce_scalar(split.group(1), key),
            second_name: split.group(2).strip(),
        }
        if keep_raw:
            out["raw"] = text
        return out

    # 4) Sima skalar
    return coerce_scalar(text, key)


# --------------------------------------------------------------------------
# Szarmaztatott, tipizalt mezok
# --------------------------------------------------------------------------

def timestamp_to_iso(text: Any) -> str | None:
    """'2025.07.15 08:00:01.002'414'5' -> '2025-07-15T08:00:01.002414'.

    A datetime/ISO felbontasa mikroszekundum, ezert a 7. (0,1 us) jegy itt
    csonkolodik. A nyers string a generikus faban valtozatlanul megmarad.
    """
    if isinstance(text, dict):
        text = text.get("value")
    if not isinstance(text, str):
        return None
    m = TS_RE.match(text.strip())
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    micro = (frac.replace("'", "") + "000000")[:6]
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}.{micro}"


def duration_to_ms(text: Any) -> float | None:
    """'00:00:00.008'642'4' -> 8.642 ms.

    Szandekosan a regi parser viselkedese: mikroszekundumra CSONKOL (nem kerekit),
    igy a v2 kimenet duration_ms erteke bitre egyezik a v1-evel. A 0,1 us-os
    7. jegy a `total_duration` nyers stringben megmarad.
    """
    if isinstance(text, dict):
        text = text.get("value")
    if not isinstance(text, str):
        return None
    m = DURATION_RE.match(text.strip())
    if not m:
        return None
    h, mi, s, frac = m.groups()
    micro = int((frac.replace("'", "") + "000000")[:6])
    total_us = (int(h) * 3600 + int(mi) * 60 + int(s)) * 1_000_000 + micro
    return round(total_us / 1000.0, 3)


# --------------------------------------------------------------------------
# Statisztika (kizarolag szerkezeti informacio, mezoertekek nelkul)
# --------------------------------------------------------------------------

def mask(text: str) -> str:
    """Ertekek maszkolasa, hogy a riport ne szivarogtasson adattartalmat."""
    masked = re.sub(r'"[^"]*"', '"..."', text)
    masked = re.sub(r"\d", "#", masked)
    return masked


@dataclass
class ParseStats:
    source: str = ""
    records: int = 0
    lines_total: int = 0
    lines_blank: int = 0
    lines_preamble: int = 0
    kv_lines: int = 0
    group_lines: int = 0
    message_headers: int = 0
    unparsed: int = 0
    unparsed_samples: Counter = field(default_factory=Counter)
    key_paths: Counter = field(default_factory=Counter)
    key_kinds: defaultdict = field(default_factory=lambda: defaultdict(Counter))
    duplicate_paths: Counter = field(default_factory=Counter)
    typed_failures: Counter = field(default_factory=Counter)
    message_count_mismatch: int = 0

    def note_path(self, path: str, value: Any) -> None:
        self.key_paths[path] += 1
        self.key_kinds[path][type(value).__name__] += 1

    def mixed_type_paths(self) -> list[tuple[str, Counter]]:
        """Utvonalak, ahol az ertek tipusa rekordonkent valtozik.

        Ezek toltik meg vegyes tipusu oszloppal a pandas DataFrame-et, ezert
        a fogyaszto oldalon kulon kezelendok.
        """
        return sorted((p, k) for p, k in self.key_kinds.items() if len(k) > 1)

    # -- riport ------------------------------------------------------------
    def print_report(self, max_paths: int = 0) -> None:
        print("=" * 72)
        print(f"PARSE RIPORT  --  {self.source}")
        print("=" * 72)
        print(f"  CDR rekord:                {self.records:,}")
        print(f"  Sorok osszesen:            {self.lines_total:,}")
        print(f"    ures sor:                {self.lines_blank:,}")
        print(f"    fajl-preambulum:         {self.lines_preamble:,}")
        print(f"    'kulcs = ertek':         {self.kv_lines:,}")
        print(f"    beagyazott blokk-fejlec: {self.group_lines:,}")
        print(f"    'Message #N:' fejlec:    {self.message_headers:,}")
        print(f"    CDR fejlec:              {self.records:,}")
        print(f"  >> FEL NEM DOLGOZOTT SOR:  {self.unparsed:,}")

        accounted = (
            self.lines_blank + self.lines_preamble + self.kv_lines
            + self.group_lines + self.message_headers + self.records + self.unparsed
        )
        print(f"  Ellenorzo osszeg:          {accounted:,} "
              f"({'OK' if accounted == self.lines_total else 'ELTERES!'})")

        if self.unparsed_samples:
            print(f"\n  Fel nem dolgozott sorok (maszkolva, top 20):")
            for sample, cnt in self.unparsed_samples.most_common(20):
                print(f"    {cnt:>8,} x  {sample[:100]}")

        if self.message_count_mismatch:
            print(f"\n  [!] 'Number of stored messages' != tenyleges message szam: "
                  f"{self.message_count_mismatch:,} CDR")

        if self.duplicate_paths:
            print(f"\n  Ismetlodo kulcs ugyanabban a blokkban -> listava alakitva:")
            for path, cnt in self.duplicate_paths.most_common():
                print(f"    {cnt:>8,} x  {path}")

        if self.typed_failures:
            print(f"\n  Tipizalas sikertelen (a nyers ertek a faban megmarad):")
            for path, cnt in self.typed_failures.most_common():
                print(f"    {cnt:>8,} x  {path}")

        mixed = self.mixed_type_paths()
        if mixed:
            print(f"\n  [!] VEGYES TIPUSU utvonalak (pandasban kulon kezelendok):")
            for path, kinds in mixed:
                breakdown = ", ".join(f"{k}: {c:,}" for k, c in kinds.most_common())
                print(f"    {path}  ->  {breakdown}")

        print(f"\n  MEZO-LELTAR ({len(self.key_paths)} kulonbozo utvonal, "
              f"csak nevek es darabszamok):")
        paths = self.key_paths.most_common(max_paths or None)
        width = max((len(p) for p, _ in paths), default=10)
        for path, cnt in sorted(paths):
            kinds = ",".join(sorted(self.key_kinds[path]))
            pct = cnt / self.records * 100 if self.records else 0
            print(f"    {path:<{width}}  {cnt:>10,}  ({pct:6.2f}% / CDR)  [{kinds}]")


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

def _assign(container: dict, key: str, value: Any, path: str, stats: ParseStats) -> Any:
    """Ertek beirasa; ismetlodo kulcs eseten listava alakit (nem ir felul)."""
    if key in container:
        stats.duplicate_paths[path] += 1
        existing = container[key]
        if isinstance(existing, list):
            existing.append(value)
        else:
            container[key] = [existing, value]
    else:
        container[key] = value
    stats.note_path(path, value)
    return value


def _record_paths(obj: Any, prefix: str, stats: ParseStats) -> None:
    """A beagyazott dict-ek kulcsutvonalainak leltara (a leveleknel mar megvan)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _record_paths(v, f"{prefix}.{k}", stats)


def _finalize(record: dict, stats: ParseStats) -> dict:
    """Szarmaztatott tipizalt mezok + konzisztencia-ellenorzes."""
    typed: dict[str, Any] = {}

    for out_key, src_key in TYPED_SOURCES.items():
        raw = record.get(src_key)
        if raw is None:
            continue
        value = duration_to_ms(raw) if out_key == "duration_ms" else timestamp_to_iso(raw)
        if value is None:
            stats.typed_failures[f"{src_key} -> {out_key}"] += 1
        else:
            typed[out_key] = value

    messages = record.get("messages") or []
    declared = record.get("number_of_stored_messages")
    if isinstance(declared, int) and declared != len(messages):
        stats.message_count_mismatch += 1

    # cdr_id + tipizalt mezok elore, utana a teljes generikus fa
    ordered = {"cdr_id": record.pop("cdr_id")}
    ordered.update(typed)
    for k, v in record.items():
        if k in ordered:                      # nevutkozes: a generikus fa nyer
            ordered[f"{k}_raw_field"] = v
        else:
            ordered[k] = v
    return ordered


def parse_records(lines: Iterable[str], stats: ParseStats,
                  keep_raw: bool = True, limit: int | None = None) -> Iterator[dict]:
    """CDR rekordokat ad vissza egyesevel (streamelve, nem tolti memoriaba a fajlt)."""
    record: dict | None = None
    stack: list[tuple[int, dict, str]] = []   # (deklaralt behuzas, container, path)

    for raw_line in lines:
        stats.lines_total += 1
        line = raw_line.rstrip("\n").rstrip()
        if not line.strip():
            stats.lines_blank += 1
            continue

        indent = len(line) - len(line.lstrip())
        text = line.strip()

        m = CDR_HEADER_RE.match(text)
        if m:
            if record is not None:
                yield _finalize(record, stats)
                if limit is not None and stats.records >= limit:
                    return
            stats.records += 1
            record = {"cdr_id": int(m.group(1))}
            stack = [(-1, record, "cdr")]
            continue

        if record is None:
            stats.lines_preamble += 1
            continue

        m = MSG_HEADER_RE.match(text)
        if m:
            stats.message_headers += 1
            msg = {"message_id": int(m.group(1))}
            record.setdefault("messages", []).append(msg)
            stack = [(-1, record, "cdr"), (indent, msg, "cdr.messages[]")]
            continue

        # a jelenlegi behuzasnal melyebb/azonos szintu blokkok lezarasa
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        _, container, base_path = stack[-1]

        m = KV_RE.match(text)
        if m:
            stats.kv_lines += 1
            key = normalize_key(m.group(1))
            value = parse_value(key, m.group(2).strip(), keep_raw=keep_raw)
            path = f"{base_path}.{key}"
            _assign(container, key, value, path, stats)
            if isinstance(value, dict):
                _record_paths(value, path, stats)
            continue

        m = GROUP_RE.match(text)
        if m:
            stats.group_lines += 1
            key = normalize_key(m.group(1))
            path = f"{base_path}.{key}"
            child: dict = {}
            _assign(container, key, child, path, stats)
            stack.append((indent, child, path))
            continue

        stats.unparsed += 1
        stats.unparsed_samples[mask(text)] += 1

    if record is not None:
        yield _finalize(record, stats)


def parse_file(input_path: str | Path, output_path: str | Path | None = None,
               *, keep_raw: bool = True, limit: int | None = None,
               compact: bool = False, encoding: str = "utf-8") -> ParseStats:
    """Vegigparsolja a fajlt es streamelve JSON tombbe irja (nem tartja memoriaban)."""
    input_path = Path(input_path)
    stats = ParseStats(source=str(input_path))
    indent = None if compact else 2

    with input_path.open("r", encoding=encoding) as src:
        records = parse_records(src, stats, keep_raw=keep_raw, limit=limit)

        if output_path is None:
            for _ in records:
                pass
            return stats

        out = Path(output_path)
        with out.open("w", encoding="utf-8") as dst:
            dst.write("[\n" if indent else "[")
            first = True
            for rec in records:
                if not first:
                    dst.write(",\n" if indent else ",")
                first = False
                blob = json.dumps(rec, ensure_ascii=False, indent=indent)
                if indent:
                    blob = "\n".join("  " + ln for ln in blob.splitlines())
                dst.write(blob)
            dst.write("\n]\n" if indent else "]")
    return stats


# --------------------------------------------------------------------------
# Lapos (DataFrame-barat) nezet + cache
# --------------------------------------------------------------------------

_MISSING = object()


def _flatten_into(obj: Any, prefix: str, out: dict) -> None:
    """Beagyazott dict -> alahuzassal osszefuzott oszlopnevek.

    A {value|code, label} parbol az ertek kapja az alap oszlopnevet, a cimke a
    '<nev>_label'-t, igy a vegyes tipusu mezokbol (pl. nr_ci) is egysegesen
    tipizalt oszlop lesz. A 'raw' kulcs kimarad (a teljes valtozat a JSON-ban).
    """
    if isinstance(obj, dict):
        rest = {k: v for k, v in obj.items() if k != "raw"}
        base = _MISSING
        for base_key in ("value", "code"):
            if base_key in rest:
                base = rest.pop(base_key)
                break
        if base is not _MISSING:
            out[prefix] = base
        for k, v in rest.items():
            _flatten_into(v, f"{prefix}_{k}" if prefix else k, out)
    elif isinstance(obj, list):
        out[prefix] = json.dumps(obj, ensure_ascii=False)
    else:
        out[prefix] = obj


def flatten_record(record: dict) -> tuple[dict, list[dict]]:
    """Egy CDR -> (cdr sor, message sorok). A message-ek kulon tablaba kerulnek."""
    cdr_row: dict = {}
    messages = record.get("messages") or []
    for key, value in record.items():
        if key == "messages":
            continue
        _flatten_into(value, key, cdr_row)

    msg_rows = []
    for msg in messages:
        row = {"cdr_id": record.get("cdr_id")}
        for key, value in msg.items():
            _flatten_into(value, key, row)
        msg_rows.append(row)
    return cdr_row, msg_rows


def to_frames(input_path: str | Path, *, limit: int | None = None,
              encoding: str = "utf-8", stats: ParseStats | None = None):
    """A nyers fajlbol ket pandas DataFrame: CDR-szintu es message-szintu."""
    import pandas as pd

    stats = stats if stats is not None else ParseStats(source=str(input_path))
    cdr_rows: list[dict] = []
    msg_rows: list[dict] = []
    with Path(input_path).open("r", encoding=encoding) as src:
        for record in parse_records(src, stats, limit=limit):
            cdr_row, rows = flatten_record(record)
            cdr_rows.append(cdr_row)
            msg_rows.extend(rows)
    return pd.DataFrame(cdr_rows), pd.DataFrame(msg_rows), stats


def _write_cache(df, base: Path) -> Path:
    """Parquet, ha van engine; kulonben pickle (nem igenyel extra csomagot)."""
    try:
        target = base.with_suffix(".parquet")
        df.to_parquet(target)
        return target
    except (ImportError, ValueError):
        target = base.with_suffix(".pkl")
        df.to_pickle(target)
        return target


def _read_cache(base: Path):
    import pandas as pd
    for suffix, reader in ((".parquet", pd.read_parquet), (".pkl", pd.read_pickle)):
        candidate = base.with_suffix(suffix)
        if candidate.exists():
            return reader(candidate), candidate
    return None, None


def load_frames(input_path: str | Path, cache_prefix: str | Path | None = None,
                *, rebuild: bool = False, limit: int | None = None,
                verbose: bool = True):
    """Cache-elt lapos nezet betoltese; ha nincs cache, felepiti a nyers fajlbol."""
    base = Path(cache_prefix) if cache_prefix else Path(str(input_path)).with_suffix("")
    cdr_base, msg_base = Path(f"{base}_cdr"), Path(f"{base}_msg")

    if not rebuild:
        cdr_df, cdr_file = _read_cache(cdr_base)
        msg_df, msg_file = _read_cache(msg_base)
        if cdr_df is not None and msg_df is not None:
            if verbose:
                print(f"Cache betoltve: {cdr_file.name}, {msg_file.name}")
            return cdr_df, msg_df

    if verbose:
        print(f"Cache epitese innen: {input_path} ... (elso alkalommal ~1 perc)")
    cdr_df, msg_df, stats = to_frames(input_path, limit=limit)
    written = [_write_cache(cdr_df, cdr_base), _write_cache(msg_df, msg_base)]
    if verbose:
        print(f"Kesz: {len(cdr_df):,} CDR / {len(msg_df):,} message  ->  "
              f"{', '.join(p.name for p in written)}")
        if stats.unparsed:
            print(f"[!] fel nem dolgozott sor: {stats.unparsed:,}")
    return cdr_df, msg_df


def main() -> None:
    ap = argparse.ArgumentParser(description="5G SBI CDR parser (struktura-vezerelt)")
    ap.add_argument("input", help="nyers CDR szovegfajl")
    ap.add_argument("-o", "--output", help="kimeneti JSON (elhagyva csak elemez)")
    ap.add_argument("--report", action="store_true", help="szerkezeti riport kiirasa")
    ap.add_argument("--limit", type=int, help="csak az elso N CDR feldolgozasa")
    ap.add_argument("--compact", action="store_true", help="tomor JSON (kisebb fajl)")
    ap.add_argument("--no-raw", action="store_true",
                    help="ne tarolja a szetbontott ertekek nyers stringjet")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--frames", metavar="PREFIX",
                    help="lapos CDR/message tabla cache epitese (PREFIX_cdr, PREFIX_msg)")
    args = ap.parse_args()

    if args.frames:
        load_frames(args.input, args.frames, rebuild=True, limit=args.limit)
        return

    stats = parse_file(args.input, args.output, keep_raw=not args.no_raw,
                       limit=args.limit, compact=args.compact, encoding=args.encoding)
    if args.report:
        stats.print_report()
    else:
        print(f"CDR rekord: {stats.records:,}   fel nem dolgozott sor: {stats.unparsed:,}")


if __name__ == "__main__":
    main()
