# Multilingual Text-to-SQL & SQL-to-MQL Engine (EN / HI / AR / ML / Manglish)

A production-hardened, execution-verified **Multilingual Text-to-SQL & SQL-to-MongoDB Engine** with **RAG-Aware QLoRA Fine-Tuning**, **Multilingual Schema Linking & Entity Grounding**, **Unseen Cross-Schema Multi-Table Benchmarking**, and **Zero-Server JSON/JSONL Document Database Support**.

Translates natural-language analytical questions across **English (`EN`)**, **Hindi (`HI`)**, **Arabic (`AR`)**, **Malayalam (`ML`)**, and **Romanized Malayalam / Manglish (`ML_roman`)** into validated, read-only SQL (**SQLite, PostgreSQL, MySQL, Snowflake, T-SQL**) or **MongoDB Aggregation Pipelines (`MQL`)**.

---

## 1. Headline Results ([RESULTS.md](RESULTS.md))

Evaluated strictly on **executed database results** with 2,000-sample cluster-bootstrapped 95% CIs and paired exact McNemar tests:

| System Configuration | Test Strict Acc ($n=160$) | Novel Templates ($n=129$) | EN | HI | AR | ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B-Instruct` Base ($k=0$) | 31.9% [23–41%] | 31.0% | 52.5% | 27.5% | 35.0% | 12.5% |
| `Qwen2.5-3B-Instruct` Base + E5 ($k=3$) | 72.5% [63–81%] | 72.1% | 87.5% | 77.5% | 72.5% | 52.5% |
| **`Qwen2.5-3B-QLoRA` Fine-Tuned ($k=0$)** | **98.1%** [96–100%] | **98.4%** | **100%** | **100%** | **100%** | 92.5% |
| **`Qwen2.5-3B-QLoRA` + E5 ($k=3$)** | **98.1%** [96–100%] | **98.4%** | **100%** | 97.5% | **100%** | **95.0%** |
| Groq `openai/gpt-oss-120b` + E5 ($k=6$) | **98.8%** [97–100%] | **99.2%** | **100%** | **100%** | **100%** | **95.0%** |

- **QLoRA Gain on 3B Model:** `+66.2` percentage points overall (`+82.5` pp on Malayalam), `106` wrong→right vs `0` right→wrong (Exact McNemar $p = 2.47 \times 10^{-32}$).
- **Unseen Cross-Schema Benchmark (`cross_schema_benchmark.py`):** 45 verified multilingual queries across **3 unseen multi-table schemas** (`ecommerce`, `hospital`, `university` — 12 tables with foreign keys, multi-hop `JOIN`s, `HAVING`, subqueries) in all 5 languages.

---

## 2. System Architecture

```text
User Question (EN / HI / AR / ML / Manglish)
   │
   ▼
[1. Multilingual Schema Linker & Entity Grounder (schema_linker.py)]
   ├── Prunes large multi-table schemas (keeps top-K tables + 1-hop FK neighbors)
   ├── Links native-script & fuzzy entities -> exact DB columns (e.g. ഇൻഡോറിലെ -> city='Indore')
   ▼
[2. Multilingual E5 Retriever (retrieval.py) + LLM Router (llm.py)]
   ├── Primary: Fine-tuned Qwen2.5-3B-QLoRA-v2 (HF ZeroGPU Space / Modal T4)
   ├── Optional fallback: Groq multi-key pool with cooldown pacing + SQLite disk cache
   ▼
[3. Read-Only AST Safety Guard (safety.py / mongo_bridge.py)]
   ├── sqlglot AST parser: enforces single read-only SELECT, blocks DDL/DML/PRAGMA/ATTACH
   ├── Handles UNKNOWN_VALUE sentinels safely & runs 1 automatic error-driven retry
   ▼
[4. Multi-Backend Execution + Dialect Output (app.py, json_db.py, mongo_bridge.py)]
   ├── Zudio SQLite / Uploaded CSV & Excel (.csv, .xlsx)
   ├── Local JSON/JSONL Document DBs (MongoDB Compass/mongoexport Extended JSON + Kaggle JSON)
   ├── Live MongoDB (local or Atlas M0 via pymongosql + SQL-to-MQL aggregation compiler)
   └── Output Dialects: SQLite, PostgreSQL, MySQL, Snowflake, T-SQL, and MongoDB (MQL)
```

---

## 3. Production Security & Observability

- **Per-Session Dataset Isolation:** User-uploaded CSV/Excel/JSON files and connected DBs are scoped to `X-Session-Id` so sessions never see or query another user's private datasets.
- **SSRF & Live-DB Protection:** `mongo_bridge.validate_mongo_uri_safety()` enforces `mongodb://` / `mongodb+srv://`, blocks cloud metadata IPs (`169.254.169.254`, `metadata.google.internal`), supports `BLOCK_PRIVATE_DB_HOSTS=1`, and gates public `/connect_mongo` behind `ENABLE_LIVE_DB_CONNECT` (disabled by default in `Dockerfile`).
- **Telemetry & Active-Learning Loop:** `GET /metrics` tracks query volume, success/retry rates, and p50/p95 latency; `POST /feedback` records 👍/👎 feedback in `.telemetry.sqlite` for iterative QLoRA refinement.

---

## 4. Quickstart

### Local Run
```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Open `http://127.0.0.1:8000` to query Zudio DB, upload `.json`/`.jsonl`/`.csv`/`.xlsx` files, or switch output dialects (including `MongoDB (MQL)`).

### Docker (Hardened Defaults)
```bash
docker build -t multilingual-text2sql .
docker run -p 8000:8000 --env-file .env multilingual-text2sql
```

### Verification & Benchmarks
```bash
# Run full automated unit & integration test suite
python -m unittest test_suite.py test_mongo_bridge.py test_json_db.py test_top1_upgrades.py -v

# Verify unseen 3-domain, 12-table, 5-language cross-schema benchmark gold queries
python cross_schema_benchmark.py --verify-gold

# Run live zero-shot cross-schema evaluation against active LLM in .env
python cross_schema_benchmark.py --run --out cross_schema_results.csv
```
