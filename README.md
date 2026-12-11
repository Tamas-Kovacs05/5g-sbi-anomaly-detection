# Válaszidő-alapú anomáliadetektálás az 5G N11 interfészen

A szakdolgozat forráskódja: anomáliadetektálás az AMF és az SMF közötti
szolgáltatáshívások válaszidején (RTT), a PDU-munkamenetek kontextusában.

> **Az adat nem nyilvános.** A vizsgálat egy éles 5G maghálózat rögzített
> jelzésforgalmán készült. Sem a nyers, sem a feldolgozott adat nem része a repónak,
> ezért a kód adat nélkül nem futtatható. A repó célja, hogy a feldolgozás és a
> kiértékelés minden lépése követhető legyen.

## A feldolgozási lánc

| lépés | fájl | bemenet → kimenet |
|---|---|---|
| 1. CDR-parszolás | `cdr_parser.py` | nyers CDR-napló → parszolt JSON |
| 2. Tábla és álnevesítés | `json_to_parquet.py` | JSON → `data/interim/sbi_full.parquet` (az előfizetői azonosítók sózott SHA-256 hash-re cserélve) |
| 3. Munkamenetek helyreállítása | `src/08_sessions/session_features.py` (a `_common.py` és a `session_builder.py` használatával) | → `data/processed/sbi_full_with_session.parquet` |
| 4. Feltáró elemzés, küszöbök, injektálás | `notebooks/munkamenet_eda_v2.ipynb` | → `reports/eredmenyek/adat/*.parquet`, a 4–6. fejezet ábrái |
| 5. Eredmények | `notebooks/eredmenyek.ipynb` | a 7.1–7.3 alfejezet ábrái |
| 6. Időbeli felosztás, gépi tanulás, valós esemény | `notebooks/ml_idobeli_felosztas.ipynb` | a 7.4–7.5 alfejezet ábrái |

A 3. lépés a dolgozat 4.3–4.5 alfejezetét valósítja meg. A munkamenetkulcs az előfizető és
a PDU Session ID párja. A határpontok:

- sikeres létrehozás;
- a lebontás utáni, a lezáráshoz már nem tartozó forgalom;
- 27,25 óránál hosszabb inaktivitás;
- mérési kiesés.

A fázis felépítés, üzem vagy lebontás lehet.

A `src/08_sessions` többi szkriptje (`feasibility`, `structure`, `degradation`,
`predictive`, `aggregation`, `conflict_409`, `relative_threshold`, `evaluation`, `09_…`,
`10_…`, `14_…`) a korai, feltáró fázisból származik. A dolgozat végleges eredményei a
notebookokban vannak, ezekből a szkriptekből a dolgozat csak néhány negatív eredményt idéz.

## Futtatás (adat birtokában)

```bash
pip install -r requirements.txt
python cdr_parser.py <nyers_naplo.txt> -o <parszolt.json> --report --compact
python json_to_parquet.py -i <parszolt.json> -o data/interim/sbi_full.parquet
python src/08_sessions/session_features.py
# majd a notebookok a fenti sorrendben (a notebooks/ mappából futtatva)
```

A `json_to_parquet.py` a `config/salt.txt` fájlból olvassa a hash sóját, és ha nincs ilyen fájl,
újat hoz létre. A só nem része a repónak.

## Adatvédelem

- Az ábrákon és a notebookok kimenetében nem szerepel előfizetői azonosító, IP-cím,
  alagútazonosító (TEID) vagy cellaazonosító.
- A telepítési változatok (Kubernetes ReplicaSet), a podok és az előfizetői hash-ek a
  repóban álnéven szerepelnek: `valtozat-1` … `valtozat-4`, `valtozat-k-podN`,
  `elofizeto-NN`. A változatok számozása az első megjelenésük sorrendjét követi. A
  dolgozatban „régi változat”-ként említett telepítés a `valtozat-1`, az „új
  változat” a `valtozat-2`. A kódban szereplő változatnevek ezért álnevek. Valódi adaton
  futtatáshoz a valódi ReplicaSet-nevekre kell visszaírni őket.
- A `munkamenet_eda_v2.ipynb` kimenetei törölve vannak, mert sok köztes táblát listáz. Az
  `eredmenyek.ipynb` 9a–9c ábráinak kimenetei (változatonkénti és előfizetőnkénti bontás)
  szintén törölve vannak. A dolgozatban szereplő változatuk azonosító nélküli, és a
  `reports/figures/` mappában található.

## Mappák

```
cdr_parser.py, json_to_parquet.py   a lánc első két lépése
src/08_sessions/                     munkamenet-helyreállítás és a feltáró szkriptek
notebooks/                           elemzés és a dolgozat ábrái
reports/figures/                     a dolgozat ábrái (PNG, PDF) és az összesített táblák (CSV)
```
