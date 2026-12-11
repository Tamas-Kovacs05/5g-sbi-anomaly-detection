# Munkamenet-helyreállítás és feltáró elemzés (08_sessions)

A mappa két részből áll:

1. **A munkamenetek helyreállítása** (`_common.py`, `session_builder.py`,
   `session_features.py`). Ez a feldolgozási lánc része, a dolgozat 4.2–4.5 alfejezete írja le.
   A notebookok ennek a kimenetét olvassák.
2. **Feltáró szkriptek** a vizsgálat korai szakaszából. A dolgozat végleges eredményei
   a `notebooks/` mappában vannak, ezekből a szkriptekből a dolgozat csak néhány negatív
   eredményt idéz.

## Futtatás

```bash
python src/08_sessions/session_features.py   # a két kimeneti tábla előállítása
python src/08_sessions/run_all.py            # opcionális: a feltáró szkriptek egymás után
```

Bemenet: `data/interim/sbi_full.parquet` (a `json_to_parquet.py` kimenete).

| kimenet | tartalom |
|---|---|
| `data/processed/sbi_full_with_session.parquet` | tranzakciószint, munkamenet-mezőkkel |
| `data/processed/sessions.parquet` | munkamenetszint (egy sor = egy munkamenet) |
| `reports/08_sessions/` | a feltáró szkriptek szöveges riportjai és ábrái |

## A helyreállítás lépései

**Tranzakciók** (`_common.py`): az üzenetszintű táblából kérés–válasz párok. A rövid
műveletnév a normalizált útvonalból jön (create, modify, release, retrieve, n1n2,
assign_ebi, notify). A PSI a kérés útvonalából, a létrehozás válaszának Location
fejlécéből vagy a külön PSI-mezőből származik. A lebontási jelölő a NAS „PDU session release
command / complete / request” üzenet, illetve a `release` művelet.

**Munkamenet-határok** (`session_builder.py`). A kulcs az előfizető (hash) és a PSI.
Egy kulcson belül időrendben vágja munkamenetekre a tranzakciókat, a határok prioritása:

1. `data_gap`: a tranzakciópár egy globális adathézagot fog közre (6 óránál hosszabb
   időszak, amikor sehol nincs tranzakció);
2. `create`: sikeres (201-es) létrehozás;
3. `release`: forgalom a lebontási jelölő után. Kivétel a lezárás „farka”: a jelölőt
   5 másodpercen belül követő notify, modify és release még az előző munkamenethez tartozik;
4. `inactivity`: a kulcson az előző tranzakció óta eltelt idő meghaladja a küszöböt.

Az inaktivitási küszöböt a kód az adatból vezeti le:
- először a létrehozással horgonyzott szakaszokban mért, biztosan munkameneten belüli
  szünetek P99,5-ét veszi, ez kb. 3 590 s;
- e fölött a szünethossz-eloszlás (log skálán becsült sűrűség) legmélyebb völgyét
  választja, ez 98 109 s, vagyis 27,25 óra.

A `--sensitivity` kapcsoló több küszöbértékkel is lefuttatja a vágást.

**Fázis** (`session_features.py`):
- `setup`: a sikeres létrehozást tartalmazó munkamenet első 30 másodperce;
- `teardown`: az első lebontási jelölőtől a munkamenet végéig. Felülírja a `setup`-ot;
- `steady`: minden más tranzakció.

A fázist a kód kizárólag protokollmezőkből és időbélyegekből számítja, a válaszidőt nem
használja.

A `session_features.py` emellett kiszámítja:
- a sorszámot a munkamenetben, az eltelt időt, a munkamenet hosszát és időtartamát;
- a nyitás és a zárás okát;
- az `is_anomaly_abs` jelzőt: a korábbi, műveletenkénti csoportos IQR-küszöb
  (Q3 + 1,5 · IQR) szerinti jelölés, összehasonlítási alapnak.

## Modulok

| modul | szerep |
|---|---|
| `_common.py` | betöltés, tranzakciók, műveletnevek, PSI, lebontási jelölő, csoportos IQR |
| `session_builder.py` | kulcsképzés, munkamenet-határok, inaktivitási küszöb, adathézagok |
| `session_features.py` | származtatott mezők, fázis, a két kimeneti tábla |
| `feasibility.py` | *feltáró:* a munkamenet-alapú elemzés megvalósíthatósága |
| `structure.py` | *feltáró:* szekvenciaminták, fázisonkénti RTT-profil |
| `degradation.py` | *feltáró:* van-e munkameneten belüli lassulás (negatív eredmény) |
| `predictive.py` | *feltáró:* előrejelzi-e a create válaszideje a munkamenet többi részét (negatív eredmény) |
| `aggregation.py` | *feltáró:* az anomáliák munkamenetenkénti csoportosulása |
| `conflict_409.py` | *feltáró:* a 409-es válaszok (újrapróbálási futamok) |
| `relative_threshold.py` | *feltáró:* a relatív küszöb első változata |
| `evaluation.py` | *feltáró:* az injektálásos kiértékelés első változata |
| `09_diagnose_giants.py` | *feltáró:* a nagyon hosszú (≥ 100 tranzakciós) munkamenetek |
| `10_diagnose_cell_confound.py` | *feltáró:* a cellaazonosító munkamenet-proxy-e |
| `14_content_type.py` | *feltáró:* a tartalomtípus mint csoportosító változó |
| `run_all.py` | a feltáró szkriptek futtatása egymás után |

A feltáró szkriptek docstringjei egy belső munkaterv pontjaira hivatkoznak (0.1–7. fázis),
és a fázisdefiníció végleges változata előtti számokat idéznek. A dolgozatban közölt
számok a notebookokból származnak.
