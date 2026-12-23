"""JSON-Level Document Database Engine (MongoDB Exports & Kaggle JSON/JSONL).

Lets your existing Qwen2.5-3B-QLoRA-v2 model query downloaded MongoDB exports
(MongoDB Compass JSON, `mongoexport` NDJSON/JSONL with Extended JSON `$oid`/`$date`/
`$numberInt`/`$numberDouble`/`$numberDecimal`) or Kaggle JSON/JSONL datasets locally
with zero MongoDB server setup and zero model retraining.

Pipeline:
  1. JSON / JSONL Parsing & Extended JSON Normalization:
       Supports:
         - JSON array of documents: `[{"a": 1}, ...]`
         - JSON Lines / NDJSON (`mongoexport` / Kaggle `.jsonl`, `.ndjson`)
         - Single-collection wrapper dict: `{"data": [...]}`, `{"records": [...]}`, etc.
         - Multi-collection database JSON: `{"orders": [...], "customers": [...]}`
       Unwraps MongoDB Extended JSON (`$oid`, `$date`, `$numberInt`, `$numberLong`,
       `$numberDouble`, `$numberDecimal`, `$binary`) and flattens nested sub-documents
       into clean SQL-safe column identifiers.
  2. Schema Introspection & Local Read-Only Store:
       Persists collections into a local read-only SQLite mirror (`?mode=ro`) and builds
       virtual `CREATE TABLE` DDL + capped `Valid values` & numeric ranges.
  3. Multilingual SQL Generation (llm.py -> Qwen2.5-3B-QLoRA-v2):
       Translates EN / HI / AR / ML / Manglish questions into read-only SQL.
  4. Read-Only AST Guard (sqlglot) + Execution + MQL Pipeline Preview:
       Validates strictly 1 read-only SELECT via `safety.py`, executes locally with
       5s timeout & 200-row cap, and attaches the equivalent MongoDB Aggregation Pipeline
       (`mql_pipeline`) when translatable via `mongo_bridge.sql_to_mql_pipeline`.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

import pandas as pd

import llm
import mongo_bridge
import safety
import schema_linker

MAX_VALID_VALUES_PER_COL = 50
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")
SQL_RESERVED = {
    "select", "from", "where", "group", "order", "table", "index",
    "insert", "update", "delete", "create", "drop", "alter", "values",
}


def clean_ident(name: str, fallback: str = "col") -> str:
    """Converts an arbitrary JSON key or filename into a safe SQL identifier."""
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip()).strip("_").lower()
    if not s or s[0].isdigit():
        s = f"{fallback}_{s}" if s else fallback
    if s in SQL_RESERVED:
        s = f"tbl_{s}"
    return s


def unwrap_extended_json(val: Any) -> Any:
    """Recursively unwraps MongoDB Extended JSON ($oid, $date, $number*, $binary) into native scalars."""
    if isinstance(val, dict):
        if len(val) == 1:
            if "$oid" in val:
                return str(val["$oid"])
            if "$date" in val:
                d = val["$date"]
                if isinstance(d, dict) and "$numberLong" in d:
                    try:
                        import datetime
                        ms = int(d["$numberLong"])
                        return datetime.datetime.fromtimestamp(
                            ms / 1000.0, tz=datetime.timezone.utc
                        ).isoformat()
                    except Exception:
                        return str(d["$numberLong"])
                return str(d)
            if "$numberInt" in val:
                try:
                    return int(val["$numberInt"])
                except Exception:
                    return str(val["$numberInt"])
            if "$numberLong" in val:
                try:
                    return int(val["$numberLong"])
                except Exception:
                    return str(val["$numberLong"])
            if "$numberDouble" in val:
                try:
                    return float(val["$numberDouble"])
                except Exception:
                    return str(val["$numberDouble"])
            if "$numberDecimal" in val:
                try:
                    return float(val["$numberDecimal"])
                except Exception:
                    return str(val["$numberDecimal"])
            if "$binary" in val:
                b = val["$binary"]
                if isinstance(b, dict):
                    return str(b.get("base64", b))
                return str(b)
            if "$uuid" in val:
                return str(val["$uuid"])
        return {k: unwrap_extended_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_extended_json(x) for x in val]
    return val


def flatten_document(doc: dict[str, Any], prefix: str = "", max_depth: int = 3) -> dict[str, Any]:
    """Flattens nested JSON objects into underscore-separated SQL-safe keys and serializes arrays."""
    out: dict[str, Any] = {}
    for raw_k, raw_v in doc.items():
        v = unwrap_extended_json(raw_v)
        k_part = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw_k).strip()).strip("_")
        key = f"{prefix}_{k_part}" if prefix else k_part
        if not key:
            key = "field"
        if isinstance(v, dict) and v and max_depth > 1:
            out.update(flatten_document(v, prefix=key, max_depth=max_depth - 1))
        elif isinstance(v, (list, dict)):
            out[key] = json.dumps(v, ensure_ascii=False, default=str)
        else:
            out[key] = v
    return out


def parse_json_payload(raw_bytes: bytes, default_collection: str) -> dict[str, list[dict[str, Any]]]:
    """Parses JSON, JSONL/NDJSON, MongoDB Compass/mongoexport, or multi-collection JSON into collections.

    Returns `{collection_name: [doc_dict, ...]}`.
    """
    try:
        text = raw_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin1").strip()

    if not text:
        raise ValueError("Uploaded JSON file is empty.")

    default_name = clean_ident(default_collection, "documents")

    # 1. Try standard JSON document first
    parsed: Any = None
    json_err: Exception | None = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        json_err = e

    if parsed is not None:
        if isinstance(parsed, list):
            docs = [d if isinstance(d, dict) else {"value": d} for d in parsed]
            if not docs:
                raise ValueError("JSON array contains 0 documents.")
            return {default_name: docs}

        if isinstance(parsed, dict):
            # Check for multi-collection or wrapper dict where values are lists of dicts
            list_keys = [
                k for k, v in parsed.items()
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v[:10])
            ]
            if len(list_keys) == 1 and list_keys[0].lower() in ("data", "records", "items", "rows", "results", "documents"):
                return {default_name: parsed[list_keys[0]]}
            if list_keys:
                collections: dict[str, list[dict[str, Any]]] = {}
                for k in list_keys:
                    cname = clean_ident(k, "collection")
                    collections[cname] = [d if isinstance(d, dict) else {"value": d} for d in parsed[k]]
                return collections
            # Single JSON document object
            return {default_name: [parsed]}

        raise ValueError("JSON root must be an array of objects, a collection object, or newline-delimited JSON.")

    # 2. Fall back to JSON Lines / NDJSON (`mongoexport` / Kaggle `.jsonl`)
    docs = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON/JSONL (line {line_no}): {e}") from json_err
        docs.append(obj if isinstance(obj, dict) else {"value": obj})

    if not docs:
        raise ValueError("JSONL file contains 0 documents.")
    return {default_name: docs}


def _build_collection_schema_and_values(
    con: sqlite3.Connection,
    table_name: str,
    df: pd.DataFrame,
    multi_collection: bool,
) -> tuple[str, list[str]]:
    ddl_row = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
    ).fetchone()
    ddl = ddl_row[0] if ddl_row else f"CREATE TABLE {table_name} (...);"
    ddl_block = f"{ddl}; -- {len(df):,} documents"

    prefix = f"{table_name}." if multi_collection else ""
    val_lines: list[str] = []
    for col in df.columns:
        if col in ("_id", "id") and df[col].nunique(dropna=True) > MAX_VALID_VALUES_PER_COL:
            continue
        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            non_null = df[col].dropna().astype(str).str.strip()
            non_null = non_null[non_null != ""]
            n_uniq = non_null.nunique()
            if 1 <= n_uniq <= MAX_VALID_VALUES_PER_COL:
                uniq = sorted(non_null.unique().tolist())
                # Skip huge serialized JSON blobs in valid values
                if all(len(u) <= 80 for u in uniq):
                    val_lines.append(f"{prefix}{col}: " + ", ".join(uniq))
            elif n_uniq > MAX_VALID_VALUES_PER_COL:
                sample_vals = non_null.head(20).tolist()
                if sample_vals and all(_ISO_DATE_RE.match(v) for v in sample_vals):
                    val_lines.append(f"{prefix}{col} (date range): {non_null.min()} to {non_null.max()}")
        elif pd.api.types.is_bool_dtype(df[col]):
            val_lines.append(f"{prefix}{col}: 0 (false), 1 (true)")
        elif pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            if not series.empty:
                mn, mx = series.min(), series.max()
                if pd.api.types.is_integer_dtype(df[col]):
                    val_lines.append(f"{prefix}{col} (numeric range): {int(mn)} to {int(mx)}")
                else:
                    val_lines.append(f"{prefix}{col} (numeric range): {float(mn):.2f} to {float(mx):.2f}")

    return ddl_block, val_lines


def ingest_json_database(
    raw_bytes: bytes,
    filename: str,
    storage_dir: str = "uploaded_datasets",
) -> dict[str, Any]:
    """Ingests a downloaded MongoDB/Kaggle JSON or JSONL file into a local read-only queryable DB."""
    os.makedirs(storage_dir, exist_ok=True)
    base_stem = os.path.splitext(os.path.basename(filename or "json_data.json"))[0]
    collections_map = parse_json_payload(raw_bytes, default_collection=base_stem)

    ds_slug = clean_ident(base_stem, "json_db")
    ds_id = f"json_{ds_slug}"
    db_path = os.path.join(storage_dir, f"{ds_id}.db")

    # Recreate cleanly so stale tables from previous uploads with the same name never linger
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    ddl_blocks: list[str] = []
    all_val_lines: list[str] = []
    columns_by_collection: dict[str, list[str]] = {}
    row_counts: dict[str, int] = {}
    multi_coll = len(collections_map) > 1

    try:
        for coll_name, raw_docs in collections_map.items():
            flat_docs = [flatten_document(d) for d in raw_docs]
            df = pd.DataFrame.from_records(flat_docs)
            if df.empty:
                continue

            # Ensure unique, safe SQL column names
            clean_cols: list[str] = []
            seen: set[str] = set()
            for i, c in enumerate(df.columns):
                cc = clean_ident(str(c), f"col_{i + 1}")
                while cc in seen:
                    cc = f"{cc}_{i + 1}"
                seen.add(cc)
                clean_cols.append(cc)
            df.columns = clean_cols

            df.to_sql(coll_name, con, if_exists="replace", index=False)
            safety.ALLOWED_TABLES.add(coll_name)

            ddl_block, val_lines = _build_collection_schema_and_values(con, coll_name, df, multi_coll)
            ddl_blocks.append(ddl_block)
            all_val_lines.extend(val_lines)
            columns_by_collection[coll_name] = clean_cols
            row_counts[coll_name] = len(df)
    finally:
        con.close()

    if not columns_by_collection:
        raise ValueError(f"No non-empty collections could be extracted from '{filename}'.")

    colls = list(columns_by_collection.keys())
    primary_coll = colls[0]
    total_docs = sum(row_counts.values())
    schema_text = (
        f"Database: Local JSON Document DB (file: {filename}, collections: {', '.join(colls)}, total docs: {total_docs:,})\n\n"
        + "\n\n".join(ddl_blocks)
    )
    values_text = "\n".join(all_val_lines) if all_val_lines else "See column types in schema."

    return {
        "id": ds_id,
        "kind": "json_db",
        "name": f"JSON DB: {filename} ({total_docs:,} docs)",
        "filename": filename,
        "db_path": db_path,
        "collections": colls,
        "primary_collection": primary_coll,
        "table_name": ", ".join(colls),
        "schema_text": schema_text,
        "values_text": values_text,
        "row_count": total_docs,
        "row_counts": row_counts,
        "columns": columns_by_collection[primary_coll],
        "columns_by_collection": columns_by_collection,
    }


def _try_compile_mql_preview(sql: str, allowed_collections: set[str], max_rows: int = 200) -> list[dict[str, Any]]:
    """Best-effort SQL -> MongoDB Aggregation Pipeline translation for transparency/inspection."""
    try:
        tree, sentinel = mongo_bridge.validate_mongo_sql(sql, allowed_collections)
        if sentinel is not None:
            return []
        _, mql_pipeline, _ = mongo_bridge.sql_to_mql_pipeline(tree, max_rows=max_rows)
        return mql_pipeline
    except Exception:
        return []


def answer_json_dataset(question: str, ds_info: dict[str, Any], max_rows: int = 200) -> dict[str, Any]:
    """Queries a local JSON/JSONL document database via Qwen2.5-3B-QLoRA-v2 + SQLGlot Guard + Read-Only Execution."""
    db_path = ds_info["db_path"]
    colls = ds_info["collections"]
    allowed = set(colls)
    for c in colls:
        safety.ALLOWED_TABLES.add(c)

    coll_hint = (
        f"table `{colls[0]}`"
        if len(colls) == 1
        else "the tables: " + ", ".join(f"`{c}`" for c in colls)
    )

    sys_prompt = (
        "You convert a user question, written in English, Hindi, Arabic, Malayalam, or Manglish, into ONE read-only SQLite SELECT query.\n"
        f"Rules: output ONLY the SQL; SELECT only; use ONLY {coll_hint} and its exact columns listed below.\n"
        "Translate place names, months, categories, and categorical values to the exact English values shown in Valid values below.\n"
        "Begin the output with ONE SQL comment line: -- Interpreted as: <one short sentence in English describing how you understood the question>\n"
        "If the question asks to rank or group, return both the label column and the aggregated metric.\n"
        "For percentage/share queries, multiply by 100.0 before dividing: ROUND(100.0 * part / whole, 2).\n"
        "Multilingual & Manglish Glossary:\n"
        "- Manglish: 'ettavum kuravu' = lowest (ORDER BY ... ASC LIMIT 1); 'ettavum kooduthal' / 'ettavum valiya' = highest (ORDER BY ... DESC LIMIT 1).\n"
        "- Malayalam: 'ഏറ്റവും കുറവ്' / 'കുറഞ്ഞ' = lowest (ASC); 'ഏറ്റവും കൂടുതൽ' / 'ഉയർന്ന' = highest (DESC).\n"
        "- Arabic: 'أقل' / 'الأضعف' / 'أدنى' = lowest (ASC); 'أعلى' / 'الأكثر' = highest (DESC).\n"
        "If the question filters on a categorical value that clearly does not exist in the Valid values below, output:\n"
        "SELECT 'UNKNOWN_VALUE: <the value from the question>' AS message;\n\n"
        f"Valid values & ranges:\n{ds_info['values_text']}\n\n{ds_info['schema_text']}"
    )

    val_index = schema_linker.extract_values_index_from_text(
        ds_info.get("values_text", ""), default_table=ds_info["primary_collection"]
    )
    grounded = schema_linker.ground_entities(question, val_index)
    hints = schema_linker.format_grounded_hints(grounded)
    user_prompt = (
        f"{hints}\n\nAnswer this question.\nQuestion: {question}\nSQL:"
        if hints
        else f"Answer this question.\nQuestion: {question}\nSQL:"
    )
    try:
        sql = llm.complete(sys_prompt, user_prompt)
    except Exception as e:
        return {"sql": "", "mql_pipeline": [], "error": f"LLM_ERROR: {e}"}

    for attempt in range(2):
        try:
            cols, rows = safety.run(sql, db_path, max_rows=max_rows)
            mql_preview = _try_compile_mql_preview(sql, allowed, max_rows=max_rows)
            res: dict[str, Any] = {
                "sql": sql,
                "collection": ds_info["primary_collection"],
                "mql_pipeline": mql_preview,
                "columns": cols,
                "rows": [list(r) for r in rows],
                "retried": attempt == 1,
            }
            m = re.search(r"--\s*Interpreted as:\s*(.+)", sql)
            if m:
                res["interpretation"] = m.group(1).strip()
            if cols == ["message"] and rows and str(rows[0][0]).startswith("UNKNOWN_VALUE"):
                val = str(rows[0][0]).split(":", 1)[1].strip()
                res["message"] = (
                    f"'{val}' was not found in JSON dataset `{ds_info['filename']}`. "
                    "Check the valid values shown in the Schema viewer."
                )
            elif not rows or all(v is None for r in rows for v in r):
                res["message"] = "The query ran accurately on your JSON database but returned 0 matching documents."
            return res
        except safety.SecurityBlockedSQL as e:
            return {"sql": sql, "mql_pipeline": [], "error": f"BLOCKED_BY_GUARD: {e}", "blocked": True, "retried": False}
        except Exception as e:
            if attempt == 1:
                return {"sql": sql, "mql_pipeline": [], "error": str(e)}
            retry_prompt = (
                f"{user_prompt}\n\nYour previous SQL failed.\n"
                f"SQL: {sql}\nError: {e}\nWrite a corrected read-only SQLite SELECT query."
            )
            try:
                sql = llm.complete(sys_prompt, retry_prompt)
            except Exception as llm_err:
                return {"sql": sql, "mql_pipeline": [], "error": f"LLM_RETRY_ERROR: {llm_err}"}

    return {"sql": sql, "mql_pipeline": [], "error": "Unexpected execution failure"}
