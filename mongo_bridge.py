"""Production SQL-to-MongoDB Bridge (Approach 1).

Enables your existing fine-tuned Qwen2.5-3B-QLoRA-v2 model (or Groq fallback via llm.py)
to query any MongoDB database (local or free MongoDB Atlas M0) in English, Hindi, Arabic,
Malayalam, or Manglish with zero retraining.

Pipeline:
  1. Schema Introspection (pymongo):
       Samples documents from MongoDB collections and builds virtual CREATE TABLE DDL
       plus a capped Valid values & numeric ranges summary.
  2. Multilingual SQL Generation (llm.py -> Qwen2.5-3B-QLoRA-v2):
       Translates the multilingual question into a standard read-only SQL SELECT query.
  3. Read-Only AST Guard (sqlglot):
       Verifies strictly one read-only SELECT against known collections, blocking all
       write/DDL/admin statements (INSERT, UPDATE, DELETE, DROP, CREATE, ALTER, etc.).
  4. SQL-to-MQL Execution (pymongosql):
       Compiles the validated SQL AST into a MongoDB Aggregation Pipeline
       ($match, $group, $project, $sort, $skip, $limit) and executes it live through
       pymongosql's DB API 2.0 cursor (`collection.aggregate(...)`) with timeout & row caps.
"""
from __future__ import annotations

import datetime
import ipaddress
import json
import os
import re
from decimal import Decimal
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pymongosql
import sqlglot
from bson import Decimal128, ObjectId
from pymongo import MongoClient
from sqlglot import exp

import llm
import schema_linker

# Strict read-only AST blocklist
FORBIDDEN_AST_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Merge,
)

DEFAULT_MAX_ROWS = 200
DEFAULT_TIMEOUT_MS = 5000
DEFAULT_SAMPLE_SIZE = 300
MAX_VALID_VALUES_PER_COL = 25


class UnsafeMongoSQL(ValueError):
    """Raised when generated SQL fails read-only AST validation or references unknown collections."""


class SecurityBlockedMongoSQL(UnsafeMongoSQL):
    """Raised on write/DDL/multi-statement violations that must fail fast without LLM retry."""


class MongoTranslationError(ValueError):
    """Raised when a SQL construct cannot be translated safely into a MongoDB Aggregation Pipeline."""


_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "169.254.170.2",
    "metadata.google.internal",
    "metadata.goog",
    "fd00:ec2::254",
}


def validate_mongo_uri_safety(uri: str, block_private_hosts: bool | None = None) -> None:
    """Blocks non-MongoDB URI schemes, cloud metadata endpoints (SSRF), and optionally private IPs."""
    raw = uri.strip()
    parts = urlsplit(raw)
    if parts.scheme not in ("mongodb", "mongodb+srv"):
        raise ValueError("Invalid URI scheme: only 'mongodb://' and 'mongodb+srv://' are permitted.")

    if block_private_hosts is None:
        block_private_hosts = os.getenv("BLOCK_PRIVATE_DB_HOSTS", "0").strip() == "1"

    host_segment = parts.netloc.rsplit("@", 1)[-1]
    hosts = [h.strip() for h in host_segment.split(",") if h.strip()]
    if not hosts:
        raise ValueError("MongoDB URI must specify a valid host.")

    for h in hosts:
        # Handle IPv6 brackets [::1]:27017 or host:port
        if h.startswith("["):
            hostname = h[1:].split("]", 1)[0].lower()
        else:
            hostname = h.split(":", 1)[0].lower()
        if not hostname:
            raise ValueError("MongoDB URI contains an empty hostname.")
        if hostname in _BLOCKED_METADATA_HOSTS or hostname.endswith(".internal"):
            raise ValueError(f"Blocked SSRF/metadata target host: '{hostname}'.")
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_link_local:
                raise ValueError(f"Blocked link-local/metadata IP: '{hostname}'.")
            if block_private_hosts and (ip.is_private or ip.is_loopback or ip.is_reserved):
                raise ValueError(f"Blocked private/loopback IP host '{hostname}' (BLOCK_PRIVATE_DB_HOSTS=1).")
        except ValueError as ip_err:
            if "Blocked " in str(ip_err):
                raise
            # Hostname is a domain name, not a literal IP
            if block_private_hosts and hostname in ("localhost", "localhost.localdomain"):
                raise ValueError(f"Blocked loopback host '{hostname}' (BLOCK_PRIVATE_DB_HOSTS=1).")


def format_mql_shell(collection: str, pipeline: list[dict[str, Any]]) -> str:
    """Formats a MongoDB aggregation pipeline as a readable mongosh command."""
    return f"db.{collection}.aggregate({json.dumps(pipeline, indent=2, ensure_ascii=False)})"


def mask_mongo_uri(uri: str) -> str:
    """Masks password credentials in a MongoDB URI before logging or returning metadata."""
    try:
        parts = urlsplit(uri.strip())
        if "@" in parts.netloc:
            creds, host = parts.netloc.rsplit("@", 1)
            user = creds.split(":", 1)[0] if ":" in creds else creds
            netloc = f"{user}:***@{host}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        return uri.strip()
    except Exception:
        return "mongodb://***"


def _serialize_value(val: Any) -> Any:
    """Converts BSON/Python values into clean JSON-serializable scalars."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, ObjectId):
        return str(val)
    if isinstance(val, Decimal128):
        return float(val.to_decimal())
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (datetime.datetime, datetime.date)):
        return val.isoformat()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, (list, dict)):
        return json.dumps(val, default=str, ensure_ascii=False)
    return str(val)


def _flatten_doc(doc: dict[str, Any], prefix: str = "", max_depth: int = 2) -> dict[str, Any]:
    """Flattens shallow nested dicts using MongoDB dot-notation (e.g. address.city)."""
    out: dict[str, Any] = {}
    for k, v in doc.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v and max_depth > 1:
            out.update(_flatten_doc(v, prefix=key, max_depth=max_depth - 1))
        else:
            out[key] = v
    return out


def _infer_sql_type(types_seen: set[str]) -> str:
    """Maps observed Python/BSON types in a collection sample to SQL DDL types."""
    non_null = types_seen - {"NULL"}
    if not non_null:
        return "TEXT"
    if non_null == {"BOOL"}:
        return "BOOLEAN"
    if non_null == {"INT"}:
        return "INTEGER"
    if non_null <= {"INT", "FLOAT"}:
        return "REAL"
    if non_null == {"DATETIME"}:
        return "TEXT"
    if non_null == {"TEXT"}:
        return "TEXT"
    if non_null <= {"JSON"}:
        return "TEXT"
    return "TEXT"


def _classify_value(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "BOOL"
    if isinstance(v, int):
        return "INT"
    if isinstance(v, (float, Decimal, Decimal128)):
        return "FLOAT"
    if isinstance(v, (datetime.datetime, datetime.date)):
        return "DATETIME"
    if isinstance(v, (list, dict)):
        return "JSON"
    return "TEXT"


# ---------------------------------------------------------------------------
# Stage 1: Schema Introspection (pymongo)
# ---------------------------------------------------------------------------

def introspect_mongodb(
    uri: str,
    database: str,
    collections: list[str] | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    max_valid_values: int = MAX_VALID_VALUES_PER_COL,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Connects to MongoDB with pymongo, samples documents, and builds virtual CREATE TABLE DDL + Valid values."""
    uri = uri.strip()
    database = database.strip()
    if not uri:
        raise ValueError("MongoDB URI cannot be empty.")
    if not database:
        raise ValueError("MongoDB database name cannot be empty.")

    validate_mongo_uri_safety(uri)

    client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms, connectTimeoutMS=timeout_ms)
    try:
        client.admin.command("ping")
        db = client[database]
        all_colls = sorted(c for c in db.list_collection_names() if not c.startswith("system."))
        if collections:
            wanted = [c.strip() for c in collections if c.strip()]
            target_colls = [c for c in wanted if c in all_colls]
            missing = [c for c in wanted if c not in all_colls]
            if missing:
                raise ValueError(f"Requested MongoDB collection(s) not found in '{database}': {missing}")
        else:
            target_colls = all_colls

        if not target_colls:
            raise ValueError(f"No user collections found in MongoDB database '{database}'.")

        ddl_blocks: list[str] = []
        val_lines: list[str] = []
        columns_by_collection: dict[str, list[str]] = {}
        row_counts: dict[str, int] = {}

        for coll_name in target_colls:
            coll = db[coll_name]
            try:
                est_count = int(coll.estimated_document_count())
            except Exception:
                est_count = int(coll.count_documents({}))
            row_counts[coll_name] = est_count

            docs = list(coll.find({}).limit(sample_size))
            field_types: dict[str, set[str]] = {}
            string_vals: dict[str, set[str]] = {}
            numeric_vals: dict[str, list[float]] = {}
            field_order: list[str] = []

            for raw_doc in docs:
                flat = _flatten_doc(raw_doc, max_depth=2)
                for field, val in flat.items():
                    if field == "_id":
                        continue
                    if field not in field_types:
                        field_types[field] = set()
                        field_order.append(field)
                    vtype = _classify_value(val)
                    field_types[field].add(vtype)
                    if vtype == "TEXT" and isinstance(val, str):
                        s = val.strip()
                        if s and len(s) <= 80:
                            bucket = string_vals.setdefault(field, set())
                            if len(bucket) <= max_valid_values + 1:
                                bucket.add(s)
                    elif vtype in ("INT", "FLOAT"):
                        num = float(val.to_decimal()) if isinstance(val, Decimal128) else float(val)
                        numeric_vals.setdefault(field, []).append(num)

            columns_by_collection[coll_name] = field_order
            col_defs = [f"  {col} {_infer_sql_type(field_types[col])}" for col in field_order]
            if not col_defs:
                col_defs = ["  _id TEXT"]
                columns_by_collection[coll_name] = ["_id"]

            ddl_blocks.append(
                f"CREATE TABLE {coll_name} (\n" + ",\n".join(col_defs) + f"\n); -- ~{est_count:,} documents"
            )

            prefix = f"{coll_name}." if len(target_colls) > 1 else ""
            for col in field_order:
                sql_t = _infer_sql_type(field_types[col])
                if sql_t == "TEXT" and col in string_vals:
                    uniq = sorted(string_vals[col])
                    if 1 <= len(uniq) <= max_valid_values:
                        val_lines.append(f"{prefix}{col}: " + ", ".join(uniq))
                elif sql_t in ("INTEGER", "REAL") and col in numeric_vals and numeric_vals[col]:
                    mn, mx = min(numeric_vals[col]), max(numeric_vals[col])
                    if sql_t == "INTEGER":
                        val_lines.append(f"{prefix}{col} (numeric range): {int(mn)} to {int(mx)}")
                    else:
                        val_lines.append(f"{prefix}{col} (numeric range): {mn:.2f} to {mx:.2f}")

        total_docs = sum(row_counts.values())
        primary_coll = target_colls[0]
        schema_text = (
            f"Database: MongoDB (database: {database}, collections: {', '.join(target_colls)})\n\n"
            + "\n\n".join(ddl_blocks)
        )
        values_text = "\n".join(val_lines) if val_lines else "See field names and types in the schema."

        return {
            "database": database,
            "masked_uri": mask_mongo_uri(uri),
            "collections": target_colls,
            "primary_collection": primary_coll,
            "columns_by_collection": columns_by_collection,
            "columns": columns_by_collection.get(primary_coll, []),
            "row_counts": row_counts,
            "row_count": total_docs,
            "schema_text": schema_text,
            "values_text": values_text,
        }
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Stage 3: Read-Only AST Guard (sqlglot)
# ---------------------------------------------------------------------------

def _split_sql_and_comment(sql: str) -> tuple[str, str]:
    """Extracts '-- Interpreted as: ...' comment (if any) and returns (interpretation, sql_body)."""
    interp = ""
    body_lines: list[str] = []
    for line in sql.splitlines():
        s = line.strip()
        if s.startswith("--"):
            m = re.match(r"--\s*Interpreted as:\s*(.+)", s, flags=re.IGNORECASE)
            if m and not interp:
                interp = m.group(1).strip()
        elif s:
            body_lines.append(line)
    return interp, "\n".join(body_lines).strip()


def _detect_unknown_value_sentinel(tree: exp.Expression) -> str | None:
    """Detects `SELECT 'UNKNOWN_VALUE: <val>' AS message` sentinel without hitting MongoDB."""
    if not isinstance(tree, exp.Select):
        return None
    if tree.args.get("from_") is not None or len(tree.expressions) != 1:
        return None
    first = tree.expressions[0]
    inner = first.this if isinstance(first, exp.Alias) else first
    if isinstance(inner, exp.Literal) and inner.is_string:
        txt = str(inner.this)
        if txt.upper().startswith("UNKNOWN_VALUE"):
            return txt.split(":", 1)[1].strip() if ":" in txt else txt
    return None


def validate_mongo_sql(sql: str, allowed_collections: set[str]) -> tuple[exp.Select, str | None]:
    """Validates strictly one read-only SELECT over allowed MongoDB collections via sqlglot AST.

    Returns (ast_select_node, unknown_value_or_None).
    """
    _, body = _split_sql_and_comment(sql)
    body = body.strip().rstrip(";").strip()
    if not body:
        raise UnsafeMongoSQL("empty query")

    try:
        trees = sqlglot.parse(body, read="sqlite")
    except Exception as e:
        raise UnsafeMongoSQL(f"cannot parse SQL: {e}")

    if len(trees) > 1:
        raise SecurityBlockedMongoSQL("exactly one SQL statement is allowed")
    if len(trees) != 1 or trees[0] is None:
        raise UnsafeMongoSQL("exactly one SQL statement is allowed")

    tree = trees[0]
    if isinstance(tree, FORBIDDEN_AST_NODES) or tree.find(*FORBIDDEN_AST_NODES):
        raise SecurityBlockedMongoSQL("write/DDL/admin statements are not allowed (read-only SELECT only)")

    if not isinstance(tree, exp.Select):
        raise SecurityBlockedMongoSQL("only read-only SELECT queries are allowed for MongoDB execution")

    sentinel = _detect_unknown_value_sentinel(tree)
    if sentinel is not None:
        return tree, sentinel

    tables = {t.name for t in tree.find_all(exp.Table) if t.name}
    ctes = {c.alias for c in tree.find_all(exp.CTE) if c.alias}
    if not tables:
        raise UnsafeMongoSQL("SELECT query must reference a MongoDB collection in FROM")

    unknown = tables - allowed_collections - ctes
    if unknown:
        raise UnsafeMongoSQL(f"unknown MongoDB collection(s): {sorted(unknown)}")

    return tree, None


# ---------------------------------------------------------------------------
# Stage 4a: SQL AST -> MongoDB Aggregation Pipeline Compiler
# ---------------------------------------------------------------------------

def _literal_value(node: exp.Expression) -> Any:
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        s = str(node.this.this)
        return -float(s) if "." in s else -int(s)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return str(node.this)
        s = str(node.this)
        try:
            return float(s) if "." in s else int(s)
        except ValueError:
            return s
    raise MongoTranslationError(f"Unsupported literal expression: {node.sql()}")


def _column_path(col: exp.Column, table_aliases: set[str]) -> str:
    """Returns the MongoDB field path, stripping table alias prefix if it matches the FROM table/alias."""
    parts = [p.name for p in col.parts if p.name]
    if len(parts) >= 2 and parts[0] in table_aliases:
        return ".".join(parts[1:])
    return ".".join(parts)


def _like_to_regex(pattern: str) -> str:
    """Converts a SQL LIKE pattern (% and _) to an anchored regex."""
    escaped = []
    for ch in pattern:
        if ch == "%":
            escaped.append(".*")
        elif ch == "_":
            escaped.append(".")
        else:
            escaped.append(re.escape(ch))
    return "^" + "".join(escaped) + "$"


def _compile_agg_expr(
    node: exp.Expression,
    table_aliases: set[str],
    field_map: dict[str, str] | None = None,
) -> Any:
    """Compiles a SQL expression into a MongoDB aggregation expression ($add, $cond, $round, etc.)."""
    if isinstance(node, exp.Paren):
        return _compile_agg_expr(node.this, table_aliases, field_map)
    if isinstance(node, (exp.Literal, exp.Boolean, exp.Null)):
        return _literal_value(node)
    if isinstance(node, exp.Neg):
        if isinstance(node.this, exp.Literal) and node.this.is_number:
            return _literal_value(node)
        return {"$multiply": [-1, _compile_agg_expr(node.this, table_aliases, field_map)]}
    if isinstance(node, exp.Column):
        path = _column_path(node, table_aliases)
        if field_map and path in field_map:
            return field_map[path]
        return f"${path}"
    if isinstance(node, exp.Add):
        return {"$add": [_compile_agg_expr(node.this, table_aliases, field_map), _compile_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.Sub):
        return {"$subtract": [_compile_agg_expr(node.this, table_aliases, field_map), _compile_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.Mul):
        return {"$multiply": [_compile_agg_expr(node.this, table_aliases, field_map), _compile_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.Div):
        num = _compile_agg_expr(node.this, table_aliases, field_map)
        den = _compile_agg_expr(node.expression, table_aliases, field_map)
        return {"$cond": [{"$eq": [den, 0]}, None, {"$divide": [num, den]}]}
    if isinstance(node, exp.Round):
        val = _compile_agg_expr(node.this, table_aliases, field_map)
        digits = _literal_value(node.args["decimals"]) if node.args.get("decimals") is not None else 0
        return {"$round": [val, int(digits)]}
    if isinstance(node, exp.Abs):
        return {"$abs": _compile_agg_expr(node.this, table_aliases, field_map)}
    if isinstance(node, exp.Lower):
        return {"$toLower": _compile_agg_expr(node.this, table_aliases, field_map)}
    if isinstance(node, exp.Upper):
        return {"$toUpper": _compile_agg_expr(node.this, table_aliases, field_map)}
    if isinstance(node, exp.Coalesce):
        exprs = [_compile_agg_expr(e, table_aliases, field_map) for e in [node.this, *node.expressions] if e is not None]
        res = exprs[-1]
        for prev in reversed(exprs[:-1]):
            res = {"$ifNull": [prev, res]}
        return res
    if isinstance(node, exp.Cast):
        inner = _compile_agg_expr(node.this, table_aliases, field_map)
        to_name = node.to.sql().upper()
        if any(k in to_name for k in ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "DEC")):
            return {"$toDouble": inner}
        if "INT" in to_name:
            return {"$toLong": inner}
        if any(k in to_name for k in ("TEXT", "CHAR", "STR")):
            return {"$toString": inner}
        return inner
    if isinstance(node, exp.Case):
        default_val = _compile_agg_expr(node.args["default"], table_aliases, field_map) if node.args.get("default") is not None else None
        cur: Any = default_val
        base_expr = _compile_agg_expr(node.this, table_aliases, field_map) if node.this is not None else None
        for if_node in reversed(node.args.get("ifs") or []):
            cond = (
                {"$eq": [base_expr, _compile_agg_expr(if_node.this, table_aliases, field_map)]}
                if base_expr is not None
                else _compile_bool_agg_expr(if_node.this, table_aliases, field_map)
            )
            then_val = _compile_agg_expr(if_node.args["true"], table_aliases, field_map)
            cur = {"$cond": [cond, then_val, cur]}
        return cur
    if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.And, exp.Or, exp.Not, exp.In, exp.Is)):
        return _compile_bool_agg_expr(node, table_aliases, field_map)

    raise MongoTranslationError(f"Unsupported SQL expression for MongoDB aggregation: {node.sql()}")


def _compile_bool_agg_expr(
    node: exp.Expression,
    table_aliases: set[str],
    field_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compiles a boolean SQL expression into MongoDB aggregation boolean operators ($eq, $and, etc.)."""
    if isinstance(node, exp.Paren):
        return _compile_bool_agg_expr(node.this, table_aliases, field_map)
    if isinstance(node, exp.And):
        return {"$and": [_compile_bool_agg_expr(node.this, table_aliases, field_map), _compile_bool_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.Or):
        return {"$or": [_compile_bool_agg_expr(node.this, table_aliases, field_map), _compile_bool_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.Not):
        return {"$not": [_compile_bool_agg_expr(node.this, table_aliases, field_map)]}
    cmp_ops = {
        exp.EQ: "$eq",
        exp.NEQ: "$ne",
        exp.GT: "$gt",
        exp.GTE: "$gte",
        exp.LT: "$lt",
        exp.LTE: "$lte",
    }
    for cls, op in cmp_ops.items():
        if isinstance(node, cls):
            return {op: [_compile_agg_expr(node.this, table_aliases, field_map), _compile_agg_expr(node.expression, table_aliases, field_map)]}
    if isinstance(node, exp.In):
        lhs = _compile_agg_expr(node.this, table_aliases, field_map)
        vals = [_compile_agg_expr(e, table_aliases, field_map) for e in node.expressions]
        return {"$in": [lhs, vals]}
    if isinstance(node, exp.Is):
        lhs = _compile_agg_expr(node.this, table_aliases, field_map)
        rhs = _compile_agg_expr(node.expression, table_aliases, field_map)
        return {"$eq": [lhs, rhs]}
    raise MongoTranslationError(f"Unsupported boolean expression in aggregation context: {node.sql()}")


def _compile_match(
    node: exp.Expression,
    table_aliases: set[str],
    field_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compiles a SQL WHERE or HAVING predicate into a MongoDB $match filter document."""
    if isinstance(node, exp.Paren):
        return _compile_match(node.this, table_aliases, field_map)

    if isinstance(node, exp.And):
        return {"$and": [_compile_match(node.this, table_aliases, field_map), _compile_match(node.expression, table_aliases, field_map)]}

    if isinstance(node, exp.Or):
        return {"$or": [_compile_match(node.this, table_aliases, field_map), _compile_match(node.expression, table_aliases, field_map)]}

    if isinstance(node, exp.Not):
        inner = node.this
        if isinstance(inner, exp.Paren):
            inner = inner.this
        if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null) and isinstance(inner.this, exp.Column):
            f = _resolve_match_field(inner.this, table_aliases, field_map)
            return {f: {"$ne": None}}
        if isinstance(inner, exp.In) and isinstance(inner.this, exp.Column):
            f = _resolve_match_field(inner.this, table_aliases, field_map)
            vals = [_literal_value(e) for e in inner.expressions]
            return {f: {"$nin": vals}}
        if isinstance(inner, (exp.Like, exp.ILike)) and isinstance(inner.this, exp.Column):
            f = _resolve_match_field(inner.this, table_aliases, field_map)
            pat = str(_literal_value(inner.expression))
            regex_doc: dict[str, Any] = {"$regex": _like_to_regex(pat)}
            if isinstance(inner, exp.ILike):
                regex_doc["$options"] = "i"
            return {f: {"$not": regex_doc}}
        if isinstance(inner, exp.Between) and isinstance(inner.this, exp.Column):
            f = _resolve_match_field(inner.this, table_aliases, field_map)
            lo = _literal_value(inner.args["low"])
            hi = _literal_value(inner.args["high"])
            return {"$or": [{f: {"$lt": lo}}, {f: {"$gt": hi}}]}
        return {"$nor": [_compile_match(inner, table_aliases, field_map)]}

    if isinstance(node, exp.Is):
        if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Null):
            f = _resolve_match_field(node.this, table_aliases, field_map)
            return {f: None}
        return {"$expr": _compile_bool_agg_expr(node, table_aliases, field_map)}

    if isinstance(node, exp.In):
        if isinstance(node.this, exp.Column) and node.expressions:
            f = _resolve_match_field(node.this, table_aliases, field_map)
            vals = [_literal_value(e) for e in node.expressions]
            return {f: {"$in": vals}}
        raise MongoTranslationError(f"Unsupported IN clause for MongoDB: {node.sql()}")

    if isinstance(node, exp.Between):
        if isinstance(node.this, exp.Column):
            f = _resolve_match_field(node.this, table_aliases, field_map)
            lo = _literal_value(node.args["low"])
            hi = _literal_value(node.args["high"])
            return {f: {"$gte": lo, "$lte": hi}}
        raise MongoTranslationError(f"Unsupported BETWEEN clause for MongoDB: {node.sql()}")

    if isinstance(node, (exp.Like, exp.ILike)):
        if isinstance(node.this, exp.Column):
            f = _resolve_match_field(node.this, table_aliases, field_map)
            pat = str(_literal_value(node.expression))
            spec: dict[str, Any] = {"$regex": _like_to_regex(pat)}
            if isinstance(node, exp.ILike):
                spec["$options"] = "i"
            return {f: spec}
        raise MongoTranslationError(f"Unsupported LIKE clause for MongoDB: {node.sql()}")

    cmp_map = {
        exp.EQ: "$eq",
        exp.NEQ: "$ne",
        exp.GT: "$gt",
        exp.GTE: "$gte",
        exp.LT: "$lt",
        exp.LTE: "$lte",
    }
    for cls, mongo_op in cmp_map.items():
        if isinstance(node, cls):
            lhs, rhs = node.this, node.expression
            if isinstance(lhs, exp.Column) and isinstance(rhs, (exp.Literal, exp.Boolean, exp.Null, exp.Neg)):
                f = _resolve_match_field(lhs, table_aliases, field_map)
                val = _literal_value(rhs)
                return {f: val} if mongo_op == "$eq" else {f: {mongo_op: val}}
            if isinstance(rhs, exp.Column) and isinstance(lhs, (exp.Literal, exp.Boolean, exp.Null, exp.Neg)):
                flip = {"$eq": "$eq", "$ne": "$ne", "$gt": "$lt", "$gte": "$lte", "$lt": "$gt", "$lte": "$gte"}[mongo_op]
                f = _resolve_match_field(rhs, table_aliases, field_map)
                val = _literal_value(lhs)
                return {f: val} if flip == "$eq" else {f: {flip: val}}
            return {"$expr": _compile_bool_agg_expr(node, table_aliases, field_map)}

    raise MongoTranslationError(f"Unsupported WHERE/HAVING predicate for MongoDB: {node.sql()}")


def _resolve_match_field(
    col: exp.Column,
    table_aliases: set[str],
    field_map: dict[str, str] | None = None,
) -> str:
    path = _column_path(col, table_aliases)
    if field_map and path in field_map:
        mapped = field_map[path]
        return mapped[1:] if isinstance(mapped, str) and mapped.startswith("$") else mapped
    return path


def _is_agg_node(node: exp.Expression) -> bool:
    return isinstance(node, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))


def _default_output_name(expr_node: exp.Expression, table_aliases: set[str], idx: int) -> str:
    if isinstance(expr_node, exp.Alias):
        return expr_node.alias
    if isinstance(expr_node, exp.Column):
        return _column_path(expr_node, table_aliases)
    return expr_node.sql(dialect="sqlite").replace(" ", "_") or f"col_{idx + 1}"


def _sanitize_mongo_key(name: str) -> str:
    """Produces an internal safe MongoDB field name (no dots or leading '$')."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_")
    return cleaned or "val"


def sql_to_mql_pipeline(
    tree: exp.Select,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[str, list[dict[str, Any]], list[str] | None]:
    """Compiles a validated sqlglot Select AST into (collection, mql_pipeline, ordered_columns).

    `ordered_columns` is None for `SELECT *`, in which case columns are inferred from returned docs.
    """
    if tree.args.get("with_") is not None:
        raise MongoTranslationError("CTEs (WITH clauses) are not yet supported in direct MongoDB translation; rewrite as a single SELECT.")
    if tree.args.get("joins"):
        raise MongoTranslationError("Multi-collection JOINs are not supported in direct MongoDB translation; query a single collection.")

    from_clause = tree.args.get("from_")
    if from_clause is None or not isinstance(from_clause.this, exp.Table):
        raise MongoTranslationError("SELECT must specify a MongoDB collection in FROM.")

    table_node: exp.Table = from_clause.this
    collection = table_node.name
    table_aliases = {collection}
    if table_node.alias:
        table_aliases.add(table_node.alias)

    pipeline: list[dict[str, Any]] = []

    # 1. WHERE -> $match
    where_node = tree.args.get("where")
    if where_node is not None:
        pipeline.append({"$match": _compile_match(where_node.this, table_aliases)})

    select_items = list(tree.expressions)
    is_select_star = len(select_items) == 1 and isinstance(select_items[0], exp.Star)
    is_distinct = tree.args.get("distinct") is not None
    group_node = tree.args.get("group")
    having_node = tree.args.get("having")
    has_agg = any(
        any(_is_agg_node(n) for n in item.walk())
        for item in select_items
    ) or (having_node is not None and any(_is_agg_node(n) for n in having_node.walk()))

    # Maps SQL expressions/aliases to post-group Mongo field names for HAVING/ORDER BY
    post_field_map: dict[str, str] = {}
    agg_sql_to_internal: dict[str, str] = {}
    ordered_cols: list[str] | None = None

    if has_agg or group_node is not None:
        # 2a. GROUP BY / Aggregates -> $group + $project
        group_exprs = list(group_node.expressions) if group_node is not None else []
        group_id_spec: Any = None
        group_key_paths: dict[str, str] = {}  # original col path -> internal _id subfield

        if group_exprs:
            group_id_spec = {}
            for i, g_expr in enumerate(group_exprs):
                if isinstance(g_expr, exp.Column):
                    path = _column_path(g_expr, table_aliases)
                    safe_key = _sanitize_mongo_key(path)
                    group_id_spec[safe_key] = f"${path}"
                    group_key_paths[path] = f"$_id.{safe_key}"
                    post_field_map[path] = f"$_id.{safe_key}"
                else:
                    safe_key = f"grp_{i}"
                    group_id_spec[safe_key] = _compile_agg_expr(g_expr, table_aliases)
                    group_key_paths[g_expr.sql(dialect="sqlite")] = f"$_id.{safe_key}"
                    post_field_map[g_expr.sql(dialect="sqlite")] = f"$_id.{safe_key}"

        group_stage: dict[str, Any] = {"_id": group_id_spec}
        distinct_count_fields: set[str] = set()
        agg_counter = 0

        def register_agg(agg_node: exp.Expression) -> str:
            nonlocal agg_counter
            norm_sql = agg_node.sql(dialect="sqlite").lower()
            if norm_sql in agg_sql_to_internal:
                return agg_sql_to_internal[norm_sql]
            internal_name = f"__agg_{agg_counter}"
            agg_counter += 1
            agg_sql_to_internal[norm_sql] = internal_name

            if isinstance(agg_node, exp.Count):
                inner = agg_node.this
                if isinstance(inner, exp.Distinct):
                    if len(inner.expressions) != 1:
                        raise MongoTranslationError("COUNT(DISTINCT ...) supports a single field in MongoDB.")
                    group_stage[internal_name] = {
                        "$addToSet": _compile_agg_expr(inner.expressions[0], table_aliases)
                    }
                    distinct_count_fields.add(internal_name)
                elif isinstance(inner, exp.Star) or inner is None:
                    group_stage[internal_name] = {"$sum": 1}
                else:
                    col_expr = _compile_agg_expr(inner, table_aliases)
                    group_stage[internal_name] = {
                        "$sum": {"$cond": [{"$ne": [col_expr, None]}, 1, 0]}
                    }
            elif isinstance(agg_node, exp.Sum):
                group_stage[internal_name] = {"$sum": _compile_agg_expr(agg_node.this, table_aliases)}
            elif isinstance(agg_node, exp.Avg):
                group_stage[internal_name] = {"$avg": _compile_agg_expr(agg_node.this, table_aliases)}
            elif isinstance(agg_node, exp.Min):
                group_stage[internal_name] = {"$min": _compile_agg_expr(agg_node.this, table_aliases)}
            elif isinstance(agg_node, exp.Max):
                group_stage[internal_name] = {"$max": _compile_agg_expr(agg_node.this, table_aliases)}
            else:
                raise MongoTranslationError(f"Unsupported aggregate function: {agg_node.sql()}")
            return internal_name

        def compile_post_group_expr(node: exp.Expression) -> Any:
            if _is_agg_node(node):
                internal = register_agg(node)
                return f"${internal}"
            if isinstance(node, exp.Paren):
                return compile_post_group_expr(node.this)
            if isinstance(node, exp.Column):
                path = _column_path(node, table_aliases)
                if path in group_key_paths:
                    return group_key_paths[path]
                if path in post_field_map:
                    return post_field_map[path]
                # Non-grouped column referenced inside SELECT alongside aggregate -> take $first
                internal = f"__first_{_sanitize_mongo_key(path)}"
                group_stage.setdefault(internal, {"$first": f"${path}"})
                return f"${internal}"
            if isinstance(node, (exp.Literal, exp.Boolean, exp.Null, exp.Neg)):
                return _compile_agg_expr(node, table_aliases, post_field_map)
            if isinstance(node, exp.Add):
                return {"$add": [compile_post_group_expr(node.this), compile_post_group_expr(node.expression)]}
            if isinstance(node, exp.Sub):
                return {"$subtract": [compile_post_group_expr(node.this), compile_post_group_expr(node.expression)]}
            if isinstance(node, exp.Mul):
                return {"$multiply": [compile_post_group_expr(node.this), compile_post_group_expr(node.expression)]}
            if isinstance(node, exp.Div):
                num = compile_post_group_expr(node.this)
                den = compile_post_group_expr(node.expression)
                return {"$cond": [{"$eq": [den, 0]}, None, {"$divide": [num, den]}]}
            if isinstance(node, exp.Round):
                val = compile_post_group_expr(node.this)
                digits = _literal_value(node.args["decimals"]) if node.args.get("decimals") is not None else 0
                return {"$round": [val, int(digits)]}
            if isinstance(node, exp.Abs):
                return {"$abs": compile_post_group_expr(node.this)}
            if isinstance(node, exp.Coalesce):
                exprs = [compile_post_group_expr(e) for e in [node.this, *node.expressions] if e is not None]
                res = exprs[-1]
                for prev in reversed(exprs[:-1]):
                    res = {"$ifNull": [prev, res]}
                return res
            if isinstance(node, exp.Cast):
                inner = compile_post_group_expr(node.this)
                to_name = node.to.sql().upper()
                if any(k in to_name for k in ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "DEC")):
                    return {"$toDouble": inner}
                if "INT" in to_name:
                    return {"$toLong": inner}
                return inner
            raise MongoTranslationError(f"Unsupported post-GROUP BY expression: {node.sql()}")

        project_stage: dict[str, Any] = {"_id": 0}
        ordered_cols = []
        alias_to_out_key: dict[str, str] = {}

        for idx, item in enumerate(select_items):
            out_name = _default_output_name(item, table_aliases, idx)
            # MongoDB projection keys cannot contain '.' or start with '$'
            safe_out = out_name.replace(".", "_").lstrip("$") or f"col_{idx + 1}"
            expr_body = item.this if isinstance(item, exp.Alias) else item
            compiled = compile_post_group_expr(expr_body)
            project_stage[safe_out] = compiled
            ordered_cols.append(safe_out)
            alias_to_out_key[out_name] = safe_out
            alias_to_out_key[out_name.lower()] = safe_out
            alias_to_out_key[expr_body.sql(dialect="sqlite").lower()] = safe_out

        # Register any aggregates referenced ONLY in HAVING or ORDER BY
        order_node = tree.args.get("order")
        if having_node is not None:
            for n in having_node.walk():
                if _is_agg_node(n):
                    register_agg(n)
        if order_node is not None:
            for ord_expr in order_node.expressions:
                for n in ord_expr.this.walk():
                    if _is_agg_node(n):
                        register_agg(n)

        pipeline.append({"$group": group_stage})

        # Add computed distinct count fields if referenced in HAVING/ORDER BY
        if distinct_count_fields:
            pipeline.append({
                "$addFields": {f: {"$size": f"${f}"} for f in sorted(distinct_count_fields)}
            })

        # HAVING -> post-$group $match
        if having_node is not None:
            having_field_map = dict(post_field_map)
            for out_k, expr_val in project_stage.items():
                if out_k != "_id" and isinstance(expr_val, str) and expr_val.startswith("$"):
                    having_field_map[out_k] = expr_val

            def _rewrite_agg_to_col(expr: exp.Expression) -> exp.Expression:
                if _is_agg_node(expr):
                    internal = agg_sql_to_internal[expr.sql(dialect="sqlite").lower()]
                    return exp.column(internal)
                return expr

            rewritten_having = having_node.this.copy().transform(_rewrite_agg_to_col)
            pipeline.append({"$match": _compile_match(rewritten_having, table_aliases, having_field_map)})

        # ORDER BY before $project (so it can sort by internal aggregates or aliases)
        if order_node is not None:
            sort_spec: dict[str, int] = {}
            for ord_item in order_node.expressions:
                direction = -1 if ord_item.args.get("desc") else 1
                target = ord_item.this
                target_sql_l = target.sql(dialect="sqlite").lower()
                if target_sql_l in agg_sql_to_internal:
                    sort_spec[agg_sql_to_internal[target_sql_l]] = direction
                elif isinstance(target, exp.Column):
                    col_path = _column_path(target, table_aliases)
                    if col_path in group_key_paths:
                        sort_spec[group_key_paths[col_path].lstrip("$")] = direction
                    elif col_path in alias_to_out_key:
                        mapped_expr = project_stage[alias_to_out_key[col_path]]
                        if isinstance(mapped_expr, str) and mapped_expr.startswith("$"):
                            sort_spec[mapped_expr.lstrip("$")] = direction
                        else:
                            # Sort after $project if it's a computed expression alias
                            sort_spec = {}
                            break
                    else:
                        sort_spec[col_path] = direction
                elif target_sql_l in alias_to_out_key:
                    mapped_expr = project_stage[alias_to_out_key[target_sql_l]]
                    if isinstance(mapped_expr, str) and mapped_expr.startswith("$"):
                        sort_spec[mapped_expr.lstrip("$")] = direction
                    else:
                        sort_spec = {}
                        break
                else:
                    sort_spec = {}
                    break

            if sort_spec:
                pipeline.append({"$sort": sort_spec})
                pipeline.append({"$project": project_stage})
            else:
                pipeline.append({"$project": project_stage})
                post_sort: dict[str, int] = {}
                for ord_item in order_node.expressions:
                    direction = -1 if ord_item.args.get("desc") else 1
                    target = ord_item.this
                    t_sql = target.sql(dialect="sqlite").lower()
                    if t_sql in alias_to_out_key:
                        post_sort[alias_to_out_key[t_sql]] = direction
                    elif isinstance(target, exp.Column):
                        cp = _column_path(target, table_aliases)
                        post_sort[alias_to_out_key.get(cp, cp.replace(".", "_"))] = direction
                if post_sort:
                    pipeline.append({"$sort": post_sort})
        else:
            pipeline.append({"$project": project_stage})

    else:
        # 2b. Non-aggregate SELECT (with optional DISTINCT, ORDER BY, OFFSET, LIMIT)
        order_node = tree.args.get("order")
        alias_names = {
            item.alias for item in select_items if isinstance(item, exp.Alias) and item.alias
        }
        sorts_by_alias = bool(
            order_node is not None
            and any(
                isinstance(oi.this, exp.Column) and _column_path(oi.this, table_aliases) in alias_names
                for oi in order_node.expressions
            )
        )

        def _build_non_agg_sort() -> dict[str, int]:
            spec: dict[str, int] = {}
            if order_node is not None:
                for ord_item in order_node.expressions:
                    direction = -1 if ord_item.args.get("desc") else 1
                    target = ord_item.this
                    if isinstance(target, exp.Column):
                        spec[_column_path(target, table_aliases)] = direction
                    else:
                        spec[target.sql(dialect="sqlite")] = direction
            return spec

        if is_distinct and not is_select_star:
            distinct_id: dict[str, Any] = {}
            project_stage = {"_id": 0}
            ordered_cols = []
            for idx, item in enumerate(select_items):
                out_name = _default_output_name(item, table_aliases, idx)
                safe_out = out_name.replace(".", "_").lstrip("$") or f"col_{idx + 1}"
                expr_body = item.this if isinstance(item, exp.Alias) else item
                distinct_id[safe_out] = _compile_agg_expr(expr_body, table_aliases)
                project_stage[safe_out] = f"$_id.{safe_out}"
                ordered_cols.append(safe_out)
            pipeline.append({"$group": {"_id": distinct_id}})
            pipeline.append({"$project": project_stage})
            sort_spec = _build_non_agg_sort()
            if sort_spec:
                pipeline.append({"$sort": sort_spec})
        elif not is_select_star:
            project_stage = {"_id": 0}
            ordered_cols = []
            for idx, item in enumerate(select_items):
                out_name = _default_output_name(item, table_aliases, idx)
                safe_out = out_name.replace(".", "_").lstrip("$") or f"col_{idx + 1}"
                expr_body = item.this if isinstance(item, exp.Alias) else item
                if isinstance(expr_body, exp.Column):
                    path = _column_path(expr_body, table_aliases)
                    if path == "_id":
                        project_stage["_id"] = 1
                        ordered_cols.append("_id")
                    else:
                        project_stage[safe_out] = 1 if safe_out == path else f"${path}"
                        ordered_cols.append(safe_out)
                else:
                    project_stage[safe_out] = _compile_agg_expr(expr_body, table_aliases)
                    ordered_cols.append(safe_out)
            sort_spec = _build_non_agg_sort()
            if sort_spec and not sorts_by_alias:
                pipeline.append({"$sort": sort_spec})
                pipeline.append({"$project": project_stage})
            else:
                pipeline.append({"$project": project_stage})
                if sort_spec:
                    pipeline.append({"$sort": sort_spec})
        else:
            sort_spec = _build_non_agg_sort()
            if sort_spec:
                pipeline.append({"$sort": sort_spec})
            pipeline.append({"$project": {"_id": 0}})
            ordered_cols = None

    # 3. OFFSET -> $skip, LIMIT -> $limit (with hard row cap)
    offset_node = tree.args.get("offset")
    if offset_node is not None and offset_node.this is not None:
        skip_val = max(0, int(_literal_value(offset_node.this)))
        if skip_val > 0:
            pipeline.append({"$skip": skip_val})

    limit_node = tree.args.get("limit")
    if limit_node is not None and limit_node.expression is not None:
        req_limit = max(1, int(_literal_value(limit_node.expression)))
        eff_limit = min(req_limit, max_rows)
    else:
        eff_limit = max_rows
    pipeline.append({"$limit": eff_limit})

    return collection, pipeline, ordered_cols


# ---------------------------------------------------------------------------
# Stage 4b: Live Execution via pymongosql
# ---------------------------------------------------------------------------

def build_pymongosql_aggregate_sql(collection: str, pipeline: list[dict[str, Any]], timeout_ms: int = DEFAULT_TIMEOUT_MS) -> str:
    """Builds the pymongosql aggregate() SQL statement with safe single-quote JSON escaping."""
    # Escape single quotes as \u0027 so PartiQL single-quoted string literals never break
    pipeline_json = json.dumps(pipeline, ensure_ascii=False).replace("'", "\\u0027")
    options_json = json.dumps({"maxTimeMS": int(timeout_ms)}).replace("'", "\\u0027")
    return f'SELECT * FROM "{collection}".aggregate(\'{pipeline_json}\', \'{options_json}\')'


def execute_mongo_sql(
    sql: str,
    uri: str,
    database: str,
    allowed_collections: set[str],
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Validates SQL via sqlglot, compiles to MQL, and runs it live against MongoDB via pymongosql."""
    tree, sentinel = validate_mongo_sql(sql, allowed_collections)
    if sentinel is not None:
        return {
            "columns": ["message"],
            "rows": [[f"UNKNOWN_VALUE: {sentinel}"]],
            "collection": "",
            "mql_pipeline": [],
        }

    collection, mql_pipeline, ordered_cols = sql_to_mql_pipeline(tree, max_rows=max_rows)
    agg_sql = build_pymongosql_aggregate_sql(collection, mql_pipeline, timeout_ms=timeout_ms)

    conn = pymongosql.connect(
        uri,
        database=database,
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
    )
    try:
        cur = conn.cursor()
        try:
            cur.execute(agg_sql)
            raw_rows = cur.fetchmany(max_rows)
            desc = cur.description or []
            desc_cols = [d[0] for d in desc]
        finally:
            cur.close()
    finally:
        conn.close()

    # Align columns in the exact SQL SELECT order
    if ordered_cols:
        if desc_cols:
            col_idx = {c: i for i, c in enumerate(desc_cols)}
            cols = ordered_cols
            rows = [
                [_serialize_value(r[col_idx[c]]) if c in col_idx else None for c in cols]
                for r in raw_rows
            ]
        else:
            cols = ordered_cols
            rows = []
    else:
        cols = desc_cols
        rows = [[_serialize_value(v) for v in r] for r in raw_rows]

    return {
        "columns": cols,
        "rows": rows,
        "collection": collection,
        "mql_pipeline": mql_pipeline,
    }


# ---------------------------------------------------------------------------
# Full End-to-End Multilingual Pipeline (Stages 1 -> 4 with 1-retry)
# ---------------------------------------------------------------------------

def build_mongo_system_prompt(mongo_info: dict[str, Any]) -> str:
    """Builds the multilingual system prompt grounded in the introspected MongoDB schema."""
    colls = mongo_info["collections"]
    coll_hint = (
        f"table `{colls[0]}`"
        if len(colls) == 1
        else "one of the tables: " + ", ".join(f"`{c}`" for c in colls)
    )
    return (
        "You convert a user question, written in English, Hindi, Arabic, Malayalam, or Manglish, into ONE read-only SQL SELECT query.\n"
        f"Rules: output ONLY the SQL; SELECT only; use ONLY {coll_hint} and its exact columns listed below.\n"
        "Use standard single-table SELECT with WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, and COUNT/SUM/AVG/MIN/MAX (avoid JOINs and CTEs).\n"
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
        f"Valid values:\n{mongo_info['values_text']}\n\n{mongo_info['schema_text']}"
    )


def answer_mongodb(
    question: str,
    mongo_info: dict[str, Any],
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """End-to-end Multilingual Text -> SQL (Qwen2.5-3B-QLoRA-v2) -> AST Guard -> MQL -> MongoDB."""
    uri = mongo_info["uri"]
    database = mongo_info["database"]
    allowed_collections = set(mongo_info["collections"])

    sys_prompt = build_mongo_system_prompt(mongo_info)
    val_index = schema_linker.extract_values_index_from_text(
        mongo_info.get("values_text", ""), default_table=mongo_info.get("primary_collection", "")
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
            exec_res = execute_mongo_sql(
                sql=sql,
                uri=uri,
                database=database,
                allowed_collections=allowed_collections,
                max_rows=max_rows,
                timeout_ms=timeout_ms,
            )
            interp, _ = _split_sql_and_comment(sql)
            cols = exec_res["columns"]
            rows = exec_res["rows"]
            res: dict[str, Any] = {
                "sql": sql,
                "collection": exec_res["collection"] or mongo_info.get("primary_collection", ""),
                "mql_pipeline": exec_res["mql_pipeline"],
                "columns": cols,
                "rows": rows,
                "retried": attempt == 1,
            }
            if interp:
                res["interpretation"] = interp
            if cols == ["message"] and rows and str(rows[0][0]).startswith("UNKNOWN_VALUE"):
                val = str(rows[0][0]).split(":", 1)[1].strip()
                res["message"] = (
                    f"'{val}' was not found in MongoDB database `{database}`. "
                    "Check the valid values shown in the Schema viewer."
                )
            elif not rows or all(v is None for r in rows for v in r):
                res["message"] = "The MongoDB aggregation ran cleanly but returned 0 matching documents."
            return res
        except SecurityBlockedMongoSQL as e:
            return {"sql": sql, "mql_pipeline": [], "error": f"BLOCKED_BY_GUARD: {e}", "blocked": True, "retried": False}
        except Exception as e:
            if attempt == 1:
                return {"sql": sql, "mql_pipeline": [], "error": str(e)}
            retry_prompt = (
                f"{user_prompt}\n\nYour previous SQL failed against MongoDB.\n"
                f"SQL: {sql}\nError: {e}\n"
                "Write a corrected single-collection read-only SQL SELECT query."
            )
            try:
                sql = llm.complete(sys_prompt, retry_prompt)
            except Exception as llm_err:
                return {"sql": sql, "mql_pipeline": [], "error": f"LLM_RETRY_ERROR: {llm_err}"}

    return {"sql": sql, "mql_pipeline": [], "error": "Unexpected MongoDB execution failure"}
