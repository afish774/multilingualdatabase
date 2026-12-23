"""Production FastAPI Backend + Auth + React SPA Server + Custom CSV/Excel/JSON & MongoDB Bridge.
Features:
  - GET  /, /login, /workspace : Serves the React + GSAP + Tailwind production SPA (`frontend/dist`)
  - POST /auth/*               : Salted PBKDF2 login/register, 1-click guest sessions, and Bearer token verification
  - POST /ask                  : Queries Zudio DB (E5 RAG), uploaded CSV/Excel/JSON datasets, or live MongoDB (SQL-to-MQL Bridge)
  - POST /upload_dataset       : Accepts .json, .jsonl, .ndjson, .csv, .xlsx, .xls files and introspects their schema
  - POST /connect_mongo        : Connects to local MongoDB or Atlas M0, introspects collections via pymongo
  - GET  /datasets, /health, /metrics & POST /feedback
Run locally:
    uvicorn app:app --reload --port 8000
"""
import os, re, io, time, json, sqlite3, collections, logging, hashlib, hmac, secrets
import pandas as pd
import sqlglot
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import pipeline, llm, safety, mongo_bridge, json_db
from retrieval import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("text2sql")

UPLOAD_DIR = "uploaded_datasets"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(
    title="Multilingual Text-to-SQL Engine (EN / HI / AR / ML / Manglish)",
    version="3.0.0",
    description="Retrieval-Augmented Multilingual Text-to-SQL with Dynamic CSV/Excel Upload & SQLGlot Guard.",
)

_RAW_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").strip()
_CORS_ORIGINS = ["*"] if _RAW_ORIGINS == "*" else [o.strip().rstrip("/") for o in _RAW_ORIGINS.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

_RETRIEVER_BACKEND = os.getenv("RETRIEVER_BACKEND", "e5").strip().lower()
try:
    ret = Retriever(backend=_RETRIEVER_BACKEND)
except Exception as _ret_err:
    logger.warning("Retriever backend '%s' unavailable (%s); falling back to tfidf.", _RETRIEVER_BACKEND, _ret_err)
    ret = Retriever(backend="tfidf")

# Registry of active datasets: dataset_id -> {id, kind, name, ...}
DATASETS: dict[str, dict] = {
    "zudio": {
        "id": "zudio",
        "kind": "sqlite",
        "name": "Demo Sales DB",
        "db_path": "zudio.db",
        "table_name": "zudio_sales",
        "schema_text": pipeline.SCHEMA,
        "values_text": pipeline.VALUES,
        "row_count": 7899,
        "columns": [
            "sale_id", "order_id", "order_date", "month", "state", "city", "postal_code",
            "store_number", "store_type", "store_open_date", "selling_area_sqft", "staff_count",
            "operating_hours", "parking_availability", "security_features", "category",
            "clothing_type", "product_id", "customer_id", "price", "quantity", "revenue", "sales_profit"
        ],
    }
}


def _clean_ident(name: str, fallback: str = "col") -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip()).strip("_").lower()
    if not s or s[0].isdigit():
        s = f"{fallback}_{s}" if s else fallback
    return s


def _register_mongo_dataset(
    uri: str,
    database: str,
    display_name: str | None = None,
    collections_filter: list[str] | None = None,
    sample_size: int = mongo_bridge.DEFAULT_SAMPLE_SIZE,
) -> dict:
    """Introspects a MongoDB database via pymongo and registers it in DATASETS."""
    info = mongo_bridge.introspect_mongodb(
        uri=uri,
        database=database,
        collections=collections_filter,
        sample_size=sample_size,
    )
    slug = _clean_ident(database, "mongodb")
    ds_id = f"mongo_{slug}"
    colls = info["collections"]
    label = (display_name or "").strip() or f"MongoDB: {database} ({len(colls)} coll, ~{info['row_count']:,} docs)"
    entry = {
        "id": ds_id,
        "kind": "mongodb",
        "name": label,
        "uri": uri.strip(),  # Never returned by GET /datasets
        "masked_uri": info["masked_uri"],
        "database": info["database"],
        "collections": colls,
        "primary_collection": info["primary_collection"],
        "table_name": ", ".join(colls),
        "schema_text": info["schema_text"],
        "values_text": info["values_text"],
        "row_count": info["row_count"],
        "row_counts": info["row_counts"],
        "columns": info["columns"],
        "columns_by_collection": info["columns_by_collection"],
    }
    DATASETS[ds_id] = entry
    return entry


def _public_dataset_info(v: dict) -> dict:
    """Returns dataset metadata safe to expose to clients (strips raw MongoDB credentials)."""
    out = {
        "id": v["id"],
        "kind": v.get("kind", "sqlite"),
        "name": v["name"],
        "table_name": v["table_name"],
        "row_count": v["row_count"],
        "columns": v["columns"],
        "schema_text": v["schema_text"],
        "values_text": v["values_text"],
    }
    if v.get("kind") == "mongodb":
        out["database"] = v["database"]
        out["collections"] = v["collections"]
        out["masked_uri"] = v["masked_uri"]
    elif v.get("kind") == "json_db":
        out["collections"] = v["collections"]
        out["filename"] = v["filename"]
    return out


# Optional auto-connect to MongoDB on startup if configured in .env
_ENV_MONGO_URI = os.getenv("MONGODB_URI", "").strip()
_ENV_MONGO_DB = os.getenv("MONGODB_DB", "").strip()
if _ENV_MONGO_URI and _ENV_MONGO_DB:
    try:
        _env_colls = [c.strip() for c in os.getenv("MONGODB_COLLECTIONS", "").split(",") if c.strip()] or None
        _reg = _register_mongo_dataset(_ENV_MONGO_URI, _ENV_MONGO_DB, collections_filter=_env_colls)
        logger.info("Auto-connected MongoDB dataset: id=%s | db=%s | colls=%s", _reg["id"], _ENV_MONGO_DB, _reg["collections"])
    except Exception as _mongo_err:
        logger.warning("Skipping startup MongoDB auto-connect (%s): %s", _ENV_MONGO_DB, _mongo_err)

_RATE_LOG: dict[str, list[float]] = collections.defaultdict(list)
RATE_LIMIT_MAX = 30
RATE_WINDOW_S = 60.0
SUPPORTED_DIALECTS = {"sqlite", "postgres", "mysql", "snowflake", "tsql", "duckdb", "mongodb"}
TELEMETRY_DB = ".telemetry.sqlite"


def _init_telemetry() -> None:
    con = sqlite3.connect(TELEMETRY_DB)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            session_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            model TEXT NOT NULL,
            dialect TEXT NOT NULL,
            latency_ms REAL NOT NULL,
            retried INTEGER NOT NULL,
            status TEXT NOT NULL,
            grounded_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            session_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            question TEXT NOT NULL,
            sql TEXT NOT NULL,
            rating INTEGER NOT NULL,
            comment TEXT NOT NULL DEFAULT ''
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'member',
            created_at REAL NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_sessions (
            token TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            email TEXT NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            title TEXT NOT NULL,
            dataset_id TEXT NOT NULL DEFAULT 'zudio',
            dialect TEXT NOT NULL DEFAULT 'sqlite',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            payload_json TEXT,
            created_at REAL NOT NULL
        )
        """
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_conv_owner ON conversations(owner_id, updated_at DESC)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_msg_chat ON chat_messages(chat_id, created_at ASC)")
    con.commit()
    con.close()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()


def _create_auth_session(user_id: str, email: str, name: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        con.execute(
            "INSERT INTO auth_sessions (token, user_id, email, name, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (token, user_id, email, name, role, time.time()),
        )
        con.commit()
    finally:
        con.close()
    return token


def _extract_bearer_token(request: Request) -> str | None:
    auth_hdr = request.headers.get("Authorization", "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip() or None
    return None


def _get_auth_user(request: Request) -> dict | None:
    token = _extract_bearer_token(request)
    if not token:
        return None
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        row = con.execute(
            "SELECT user_id, email, name, role FROM auth_sessions WHERE token = ?",
            (token,),
        ).fetchone()
    finally:
        con.close()
    if not row:
        return None
    return {"id": row[0], "email": row[1], "name": row[2], "role": row[3]}


def _get_chat_owner_id(request: Request) -> str:
    """Scopes chat threads strictly to the authenticated user (or browser session if anonymous)."""
    user = _get_auth_user(request)
    if user:
        return str(user["id"])
    return _get_session_id(request)


def _auto_chat_title(question: str) -> str:
    clean = re.sub(r"\s+", " ", question.strip())
    if len(clean) <= 52:
        return clean or "New chat"
    return clean[:51].rstrip() + "…"


def _ensure_conversation(owner_id: str, chat_id: str | None, dataset_id: str, dialect: str, first_question: str) -> tuple[str, str]:
    now = time.time()
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        if chat_id:
            row = con.execute(
                "SELECT id, title FROM conversations WHERE id = ? AND owner_id = ?",
                (chat_id, owner_id),
            ).fetchone()
            if row:
                cid, title = row[0], row[1]
                if title in ("New chat", ""):
                    title = _auto_chat_title(first_question)
                con.execute(
                    "UPDATE conversations SET title = ?, dataset_id = ?, dialect = ?, updated_at = ? WHERE id = ?",
                    (title, dataset_id, dialect, now, cid),
                )
                con.commit()
                return cid, title

        cid = f"chat_{secrets.token_hex(8)}"
        title = _auto_chat_title(first_question)
        con.execute(
            "INSERT INTO conversations (id, owner_id, title, dataset_id, dialect, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cid, owner_id, title, dataset_id, dialect, now, now),
        )
        con.commit()
        return cid, title
    finally:
        con.close()


def _append_chat_exchange(owner_id: str, chat_id: str, question: str, response_payload: dict) -> None:
    now = time.time()
    user_msg_id = f"msg_{secrets.token_hex(8)}"
    asst_msg_id = f"msg_{secrets.token_hex(8)}"
    summary = response_payload.get("interpretation") or response_payload.get("message") or response_payload.get("error") or ""
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        con.execute(
            "INSERT INTO chat_messages (id, chat_id, owner_id, role, content, payload_json, created_at) VALUES (?, ?, ?, 'user', ?, NULL, ?)",
            (user_msg_id, chat_id, owner_id, question, now),
        )
        con.execute(
            "INSERT INTO chat_messages (id, chat_id, owner_id, role, content, payload_json, created_at) VALUES (?, ?, ?, 'assistant', ?, ?, ?)",
            (asst_msg_id, chat_id, owner_id, summary, json.dumps(response_payload, ensure_ascii=False, default=str), now + 0.001),
        )
        con.execute("UPDATE conversations SET updated_at = ? WHERE id = ? AND owner_id = ?", (now + 0.001, chat_id, owner_id))
        con.commit()
    finally:
        con.close()


def _log_telemetry(
    session_id: str,
    dataset_id: str,
    source_type: str,
    model: str,
    dialect: str,
    latency_ms: float,
    retried: bool,
    status: str,
    grounded_count: int = 0,
) -> None:
    try:
        con = sqlite3.connect(TELEMETRY_DB)
        con.execute(
            "INSERT INTO query_logs (ts, session_id, dataset_id, source_type, model, dialect, latency_ms, retried, status, grounded_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), session_id, dataset_id, source_type, model, dialect, latency_ms, int(retried), status, grounded_count),
        )
        con.commit()
        con.close()
    except Exception:
        pass


_init_telemetry()


def _get_session_id(request: Request) -> str:
    raw = (request.headers.get("X-Session-Id") or "default").strip()
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "", raw)[:64]
    return cleaned or "default"


def _dataset_visible_to_session(entry: dict, session_id: str) -> bool:
    owner = entry.get("owner_session")
    return owner is None or owner == session_id


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")
MAX_VALID_VALUES_PER_COL = 50


def _build_dynamic_schema_and_values(db_path: str, table_name: str, df: pd.DataFrame) -> tuple[str, str]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ddl_row = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table_name,)).fetchone()
    ddl = ddl_row[0] if ddl_row else f"CREATE TABLE {table_name} (...);"

    val_lines = []
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype):
            non_null = df[col].dropna().astype(str).str.strip()
            non_null = non_null[non_null != ""]
            n_uniq = int(non_null.nunique())
            if 1 <= n_uniq <= MAX_VALID_VALUES_PER_COL:
                uniq = sorted(non_null.unique().tolist())
                if all(len(u) <= 80 for u in uniq):
                    val_lines.append(f"{col}: " + ", ".join(uniq))
            elif n_uniq > MAX_VALID_VALUES_PER_COL:
                sample_vals = non_null.head(20).tolist()
                if sample_vals and all(_ISO_DATE_RE.match(v) for v in sample_vals):
                    val_lines.append(f"{col} (date range): {non_null.min()} to {non_null.max()}")
        elif pd.api.types.is_bool_dtype(df[col]):
            val_lines.append(f"{col}: 0 (false), 1 (true)")
        elif pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            if not series.empty:
                mn, mx = series.min(), series.max()
                val_lines.append(f"{col} (numeric range): {mn} to {mx}")
    con.close()
    schema_str = f"Database: SQLite (table: {table_name}, rows: {len(df)})\n\n{ddl};"
    values_str = "\n".join(val_lines) if val_lines else "See column types in schema."
    return schema_str, values_str


def _answer_custom_dataset(question: str, ds_info: dict) -> dict:
    """Executes multilingual Text-to-SQL on a dynamically uploaded CSV/Excel dataset using the same SQLGlot safety guard."""
    db_path = ds_info["db_path"]
    table_name = ds_info["table_name"]
    safety.ALLOWED_TABLES.add(table_name)

    sys_prompt = (
        "You convert a user question, written in English, Hindi, Arabic, Malayalam, or Manglish, into ONE read-only SQLite SELECT query.\n"
        f"Rules: output ONLY the SQL; SELECT only; use ONLY the table `{table_name}` and its exact columns listed below.\n"
        "Begin the output with ONE SQL comment line: -- Interpreted as: <one short sentence in English describing how you understood the question>\n"
        "If the question asks to rank or group, return both the label column and the aggregated metric.\n"
        "If the question filters on a categorical value that clearly does not exist in the Valid Values below, output:\n"
        "SELECT 'UNKNOWN_VALUE: <the value from the question>' AS message;\n\n"
        f"Valid values & ranges:\n{ds_info['values_text']}\n\n{ds_info['schema_text']}"
    )

    user_prompt = f"Answer this question using table `{table_name}`.\nQuestion: {question}\nSQL:"
    try:
        sql = llm.complete(sys_prompt, user_prompt)
    except Exception as e:
        return {"sql": "", "error": f"LLM_ERROR: {e}"}

    for attempt in range(2):
        try:
            cols, rows = safety.run(sql, db_path)
            res = {"sql": sql, "columns": cols, "rows": rows, "retried": attempt == 1}
            m = re.search(r"--\s*Interpreted as:\s*(.+)", sql)
            if m:
                res["interpretation"] = m.group(1).strip()
            if cols == ["message"] and rows and str(rows[0][0]).startswith("UNKNOWN_VALUE"):
                val = str(rows[0][0]).split(":", 1)[1].strip()
                res["message"] = f"'{val}' was not found in the uploaded dataset `{table_name}`. Check the valid column values shown in the Schema viewer."
            elif not rows or all(v is None for r in rows for v in r):
                res["message"] = "The query ran accurately on your uploaded dataset but returned 0 matching rows."
            return res
        except safety.SecurityBlockedSQL as e:
            return {"sql": sql, "error": f"BLOCKED_BY_GUARD: {e}", "blocked": True, "retried": False}
        except Exception as e:
            if attempt == 1:
                return {"sql": sql, "error": str(e)}
            retry_prompt = f"{user_prompt}\n\nYour previous SQL failed.\nSQL: {sql}\nError: {e}\nWrite a corrected SQLite SELECT query."
            try:
                sql = llm.complete(sys_prompt, retry_prompt)
            except Exception as llm_err:
                return {"sql": sql, "error": f"LLM_RETRY_ERROR: {llm_err}"}
    return {"sql": sql, "error": "Unexpected execution failure"}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    k: int = Field(default=6, ge=0, le=10)
    dialect: str = Field(default="sqlite")
    dataset_id: str = Field(default="zudio")
    chat_id: str | None = Field(default=None, max_length=64)
    save_chat: bool = Field(default=False)


class CreateChatRequest(BaseModel):
    title: str = Field(default="New chat", max_length=120)
    dataset_id: str = Field(default="zudio", max_length=128)
    dialect: str = Field(default="sqlite", max_length=32)


class RenameChatRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ConnectMongoRequest(BaseModel):
    uri: str = Field(..., min_length=10, max_length=1000, description="MongoDB URI (local mongodb://... or Atlas M0 mongodb+srv://...)")
    database: str = Field(..., min_length=1, max_length=128, description="MongoDB database name")
    name: str | None = Field(default=None, max_length=120, description="Optional display name in UI")
    collections: list[str] | None = Field(default=None, description="Optional subset of collection names to expose")
    sample_size: int = Field(default=300, ge=10, le=2000)


class FeedbackRequest(BaseModel):
    dataset_id: str = Field(default="zudio", max_length=128)
    question: str = Field(..., min_length=1, max_length=500)
    sql: str = Field(default="", max_length=4000)
    rating: int = Field(..., ge=-1, le=1, description="1 for helpful, -1 for incorrect")
    comment: str = Field(default="", max_length=500)


class AuthRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=180)
    password: str = Field(..., min_length=6, max_length=128)


class AuthLoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=180)
    password: str = Field(..., min_length=6, max_length=128)


def _transpile_sql(
    sql_text: str,
    target_dialect: str,
    allowed_tables: set[str] | None = None,
) -> tuple[str, list[dict], str]:
    """Transpiles SQL to target SQL dialect OR MongoDB MQL shell syntax.

    Returns `(display_query, mql_pipeline, dialect_note)`.
    """
    target = target_dialect.lower().strip()
    if not sql_text or target == "sqlite" or target not in SUPPORTED_DIALECTS:
        return sql_text, [], ""

    if target == "mongodb":
        try:
            tables = allowed_tables or set(safety.ALLOWED_TABLES)
            tree, sentinel = mongo_bridge.validate_mongo_sql(sql_text, tables)
            if sentinel is not None:
                return sql_text, [], ""
            coll, pipe, _ = mongo_bridge.sql_to_mql_pipeline(tree)
            lines = sql_text.splitlines()
            comments = [ln for ln in lines if ln.strip().startswith("--")]
            mql_str = mongo_bridge.format_mql_shell(coll, pipe)
            header = "\n".join(comments) + "\n" if comments else ""
            return header + mql_str, pipe, ""
        except Exception as e:
            return sql_text, [], f"MQL dialect preview skipped ({e}); executed read-only SQLite instead."

    lines = sql_text.splitlines()
    comments = [ln for ln in lines if ln.strip().startswith("--")]
    body = "\n".join(ln for ln in lines if not ln.strip().startswith("--")).strip().rstrip(";")
    try:
        transpiled = sqlglot.transpile(body, read="sqlite", write=target, pretty=False)[0] + ";"
        return (("\n".join(comments) + "\n" + transpiled).strip() if comments else transpiled), [], ""
    except Exception:
        return sql_text, [], ""


@app.get("/health")
def health():
    prov, mod = llm.get_active_provider_and_model()
    return {
        "status": "ok",
        "provider": prov,
        "model": mod,
        "retriever_backend": ret.backend,
        "datasets_loaded": list(DATASETS.keys()),
    }


@app.post("/auth/register")
def auth_register(req: AuthRegisterRequest):
    email = req.email.strip().lower()
    name = req.name.strip()
    if "@" not in email or "." not in email.split("@", 1)[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    user_id = f"usr_{secrets.token_hex(8)}"
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(req.password, salt)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        exists = con.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="An account with this email already exists. Try signing in.")
        con.execute(
            "INSERT INTO users (id, email, name, password_hash, salt, role, created_at) VALUES (?, ?, ?, ?, ?, 'member', ?)",
            (user_id, email, name, pw_hash, salt, time.time()),
        )
        con.commit()
    finally:
        con.close()
    token = _create_auth_session(user_id, email, name, "member")
    return {"token": token, "user": {"id": user_id, "email": email, "name": name, "role": "member"}}


@app.post("/auth/login")
def auth_login(req: AuthLoginRequest):
    email = req.email.strip().lower()
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        row = con.execute(
            "SELECT id, email, name, password_hash, salt, role FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    finally:
        con.close()
    if not row:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    expected_hash = _hash_password(req.password, row[4])
    if not hmac.compare_digest(expected_hash, row[3]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = _create_auth_session(row[0], row[1], row[2], row[5])
    return {"token": token, "user": {"id": row[0], "email": row[1], "name": row[2], "role": row[5]}}


@app.post("/auth/guest")
def auth_guest():
    guest_id = f"guest_{secrets.token_hex(6)}"
    name = "Guest Analyst"
    email = f"{guest_id}@guest.local"
    token = _create_auth_session(guest_id, email, name, "guest")
    return {"token": token, "user": {"id": guest_id, "email": email, "name": name, "role": "guest"}}


@app.get("/auth/me")
def auth_me(request: Request):
    user = _get_auth_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return {"user": user}


@app.post("/auth/logout")
def auth_logout(request: Request):
    token = _extract_bearer_token(request)
    if token:
        con = sqlite3.connect(TELEMETRY_DB)
        try:
            con.execute("DELETE FROM auth_sessions WHERE token = ?", (token,))
            con.commit()
        finally:
            con.close()
    return {"status": "ok"}


@app.get("/chats")
def list_chats(request: Request):
    """Lists all chat conversations belonging to the authenticated user (newest first)."""
    owner_id = _get_chat_owner_id(request)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        rows = con.execute(
            """
            SELECT c.id, c.title, c.dataset_id, c.dialect, c.created_at, c.updated_at,
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.chat_id = c.id) AS msg_count
            FROM conversations c
            WHERE c.owner_id = ?
            ORDER BY c.updated_at DESC
            LIMIT 100
            """,
            (owner_id,),
        ).fetchall()
    finally:
        con.close()
    return {
        "chats": [
            {
                "id": r[0],
                "title": r[1],
                "dataset_id": r[2],
                "dialect": r[3],
                "created_at": r[4],
                "updated_at": r[5],
                "message_count": r[6],
            }
            for r in rows
        ]
    }


@app.post("/chats")
def create_chat(req: CreateChatRequest, request: Request):
    owner_id = _get_chat_owner_id(request)
    cid = f"chat_{secrets.token_hex(8)}"
    now = time.time()
    title = req.title.strip() or "New chat"
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        con.execute(
            "INSERT INTO conversations (id, owner_id, title, dataset_id, dialect, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cid, owner_id, title, req.dataset_id, req.dialect, now, now),
        )
        con.commit()
    finally:
        con.close()
    return {
        "chat": {
            "id": cid,
            "title": title,
            "dataset_id": req.dataset_id,
            "dialect": req.dialect,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }
    }


@app.get("/chats/{chat_id}")
def get_chat(chat_id: str, request: Request):
    owner_id = _get_chat_owner_id(request)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        conv = con.execute(
            "SELECT id, title, dataset_id, dialect, created_at, updated_at FROM conversations WHERE id = ? AND owner_id = ?",
            (chat_id, owner_id),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Chat not found.")
        msgs = con.execute(
            "SELECT id, role, content, payload_json, created_at FROM chat_messages WHERE chat_id = ? AND owner_id = ? ORDER BY created_at ASC",
            (chat_id, owner_id),
        ).fetchall()
    finally:
        con.close()

    parsed_msgs = []
    for m in msgs:
        result_obj = None
        if m[3]:
            try:
                result_obj = json.loads(m[3])
            except Exception:
                result_obj = None
        parsed_msgs.append(
            {
                "id": m[0],
                "role": m[1],
                "content": m[2],
                "result": result_obj,
                "created_at": m[4],
            }
        )

    return {
        "chat": {
            "id": conv[0],
            "title": conv[1],
            "dataset_id": conv[2],
            "dialect": conv[3],
            "created_at": conv[4],
            "updated_at": conv[5],
            "message_count": len(parsed_msgs),
        },
        "messages": parsed_msgs,
    }


@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, req: RenameChatRequest, request: Request):
    owner_id = _get_chat_owner_id(request)
    title = req.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        cur = con.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND owner_id = ?",
            (title, time.time(), chat_id, owner_id),
        )
        con.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chat not found.")
    finally:
        con.close()
    return {"status": "ok", "id": chat_id, "title": title}


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request):
    owner_id = _get_chat_owner_id(request)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        cur = con.execute("DELETE FROM conversations WHERE id = ? AND owner_id = ?", (chat_id, owner_id))
        con.execute("DELETE FROM chat_messages WHERE chat_id = ? AND owner_id = ?", (chat_id, owner_id))
        con.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chat not found.")
    finally:
        con.close()
    return {"status": "ok", "id": chat_id}


@app.get("/datasets")
def list_datasets(request: Request):
    session_id = _get_session_id(request)
    return {
        k: _public_dataset_info(v)
        for k, v in DATASETS.items()
        if _dataset_visible_to_session(v, session_id)
    }


@app.get("/metrics")
def get_metrics():
    """Returns operational telemetry: query volume, success/retry rates, p50/p95 latency, and user feedback."""
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        rows = con.execute("SELECT source_type, latency_ms, retried, status FROM query_logs").fetchall()
        fb_pos = con.execute("SELECT COUNT(*) FROM feedback WHERE rating > 0").fetchone()[0]
        fb_neg = con.execute("SELECT COUNT(*) FROM feedback WHERE rating < 0").fetchone()[0]
    finally:
        con.close()

    total = len(rows)
    if total == 0:
        return {
            "total_queries": 0,
            "success_rate_pct": 0.0,
            "retry_rate_pct": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "feedback_positive": fb_pos,
            "feedback_negative": fb_neg,
            "by_source_type": {},
        }

    ok_cnt = sum(1 for r in rows if r[3] == "ok")
    retry_cnt = sum(1 for r in rows if r[2])
    latencies = sorted(float(r[1]) for r in rows)
    p50 = latencies[int(0.50 * (total - 1))]
    p95 = latencies[int(0.95 * (total - 1))]
    by_src: dict[str, int] = collections.Counter(r[0] for r in rows)
    return {
        "total_queries": total,
        "success_rate_pct": round(100.0 * ok_cnt / total, 1),
        "retry_rate_pct": round(100.0 * retry_cnt / total, 1),
        "p50_latency_ms": round(p50, 1),
        "p95_latency_ms": round(p95, 1),
        "feedback_positive": fb_pos,
        "feedback_negative": fb_neg,
        "by_source_type": dict(by_src),
    }


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest, request: Request):
    """Logs thumbs-up/down user feedback to .telemetry.sqlite for active-learning QLoRA refinement."""
    session_id = _get_session_id(request)
    con = sqlite3.connect(TELEMETRY_DB)
    try:
        con.execute(
            "INSERT INTO feedback (ts, session_id, dataset_id, question, sql, rating, comment) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), session_id, req.dataset_id, req.question.strip(), req.sql.strip(), req.rating, req.comment.strip()),
        )
        con.commit()
    finally:
        con.close()
    return {"status": "ok"}


@app.post("/connect_mongo")
def connect_mongo(req: ConnectMongoRequest, request: Request):
    """Connects to a MongoDB instance (local or Atlas M0), introspects collections, and registers it for the caller session."""
    if os.getenv("ENABLE_LIVE_DB_CONNECT", "1").strip() == "0":
        raise HTTPException(
            status_code=403,
            detail="Live external DB connections are disabled on this server (ENABLE_LIVE_DB_CONNECT=0). Upload a JSON/JSONL export instead.",
        )

    session_id = _get_session_id(request)
    try:
        entry = _register_mongo_dataset(
            uri=req.uri,
            database=req.database,
            display_name=req.name,
            collections_filter=req.collections,
            sample_size=req.sample_size,
        )
        entry["owner_session"] = session_id
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"MongoDB connection/introspection failed: {e}")

    logger.info(
        "Connected MongoDB dataset: id=%s | db=%s | uri=%s | colls=%s",
        entry["id"],
        entry["database"],
        entry["masked_uri"],
        entry["collections"],
    )
    return {
        "status": "ok",
        "dataset": _public_dataset_info(entry),
    }


@app.post("/upload_json")
@app.post("/upload_dataset")
async def upload_dataset(request: Request, file: UploadFile = File(...)):
    session_id = _get_session_id(request)
    fname = file.filename or "uploaded_data.json"
    ext = os.path.splitext(fname)[1].lower()
    if ext not in (".csv", ".xlsx", ".xls", ".json", ".jsonl", ".ndjson"):
        raise HTTPException(
            status_code=400,
            detail="Supported formats: .json, .jsonl, .ndjson (MongoDB/Kaggle exports), .csv, .xlsx, .xls.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 50 MB limit.")

    # JSON / JSONL / NDJSON document databases (MongoDB exports & Kaggle JSON datasets)
    if ext in (".json", ".jsonl", ".ndjson"):
        try:
            entry = json_db.ingest_json_database(raw_bytes, fname, storage_dir=UPLOAD_DIR)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse JSON database {fname}: {e}")
        entry["owner_session"] = session_id
        DATASETS[entry["id"]] = entry
        logger.info(
            "Uploaded JSON database: id=%s | colls=%s | docs=%d",
            entry["id"],
            entry["collections"],
            entry["row_count"],
        )
        return {
            "status": "ok",
            "dataset": _public_dataset_info(entry),
        }

    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin1")
        else:
            df = pd.read_excel(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse {fname}: {e}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded file contains 0 rows.")

    # Clean column names into safe SQLite identifiers
    clean_cols = []
    seen_cols = set()
    for i, c in enumerate(df.columns):
        cc = _clean_ident(str(c), f"col_{i+1}")
        while cc in seen_cols:
            cc = f"{cc}_{i+1}"
        seen_cols.add(cc)
        clean_cols.append(cc)
    df.columns = clean_cols

    base_name = _clean_ident(os.path.splitext(fname)[0], "custom_table")
    ds_id = f"custom_{base_name}"
    table_name = base_name if base_name not in ("select", "table", "where", "group", "order") else f"tbl_{base_name}"
    db_path = os.path.join(UPLOAD_DIR, f"{ds_id}.db")

    con = sqlite3.connect(db_path)
    df.to_sql(table_name, con, if_exists="replace", index=False)
    con.close()

    safety.ALLOWED_TABLES.add(table_name)
    schema_text, values_text = _build_dynamic_schema_and_values(db_path, table_name, df)

    DATASETS[ds_id] = {
        "id": ds_id,
        "kind": "sqlite",
        "owner_session": session_id,
        "name": f"{fname} ({len(df):,} rows)",
        "db_path": db_path,
        "table_name": table_name,
        "schema_text": schema_text,
        "values_text": values_text,
        "row_count": len(df),
        "columns": clean_cols,
    }
    logger.info("Uploaded custom dataset: id=%s | table=%s | rows=%d | cols=%d", ds_id, table_name, len(df), len(clean_cols))
    return {
        "status": "ok",
        "dataset": DATASETS[ds_id],
    }


@app.post("/ask")
def ask(req: AskRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    _RATE_LOG[client_ip] = [t for t in _RATE_LOG[client_ip] if now - t < RATE_WINDOW_S]
    if len(_RATE_LOG[client_ip]) >= RATE_LIMIT_MAX:
        raise HTTPException(status_code=429, detail="Rate limit exceeded (max 30 requests/minute). Please wait a moment.")
    _RATE_LOG[client_ip].append(now)

    q_clean = req.question.strip()
    if not q_clean:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    session_id = _get_session_id(request)
    if req.dataset_id in DATASETS and _dataset_visible_to_session(DATASETS[req.dataset_id], session_id):
        ds_id = req.dataset_id
    elif req.dataset_id in DATASETS:
        raise HTTPException(status_code=403, detail="Dataset belongs to another session.")
    else:
        ds_id = "zudio"

    ds_entry = DATASETS[ds_id]
    ds_kind = ds_entry.get("kind", "sqlite")
    t0 = time.time()
    if ds_id == "zudio":
        out = pipeline.answer(q_clean, ret, k=req.k)
    elif ds_kind == "mongodb":
        out = mongo_bridge.answer_mongodb(q_clean, ds_entry)
    elif ds_kind == "json_db":
        out = json_db.answer_json_dataset(q_clean, ds_entry)
    else:
        out = _answer_custom_dataset(q_clean, ds_entry)

    latency_ms = round((time.time() - t0) * 1000, 1)
    prov, mod = llm.get_active_provider_and_model()

    raw_sql = out.get("sql", "")
    mql_pipeline = out.get("mql_pipeline", [])
    dialect_note = ""
    if ds_kind == "mongodb":
        display_sql = raw_sql
        out_dialect = "mongodb (mql)"
    else:
        allowed_for_transpile = (
            set(ds_entry["collections"])
            if ds_kind == "json_db"
            else ({"zudio_sales", "state_regions"} if ds_id == "zudio" else {ds_entry["table_name"]})
        )
        display_sql, transpiled_mql, dialect_note = _transpile_sql(raw_sql, req.dialect, allowed_for_transpile)
        if transpiled_mql and not mql_pipeline:
            mql_pipeline = transpiled_mql
        out_dialect = "mongodb (mql)" if req.dialect.lower().strip() == "mongodb" else req.dialect.lower()

    status_str = "blocked" if out.get("blocked") else ("error" if out.get("error") else "ok")
    _log_telemetry(
        session_id=session_id,
        dataset_id=ds_id,
        source_type=ds_kind,
        model=mod,
        dialect=out_dialect,
        latency_ms=latency_ms,
        retried=bool(out.get("retried", False)),
        status=status_str,
        grounded_count=len(out.get("grounded_entities", [])),
    )

    msg = out.get("message", "")
    if dialect_note:
        msg = f"{msg} | {dialect_note}".strip(" |")

    logger.info("ask | ds=%s | kind=%s | status=%s | latency_ms=%s | model=%s", ds_id, ds_kind, status_str.upper(), latency_ms, mod)

    resp_payload = {
        "question": q_clean,
        "dataset_id": ds_id,
        "source_type": ds_kind,
        "table_name": out.get("collection") or ds_entry["table_name"],
        "interpretation": out.get("interpretation", ""),
        "sql": display_sql,
        "sqlite_executed": raw_sql,
        "mql_pipeline": mql_pipeline,
        "grounded_entities": out.get("grounded_entities", []),
        "dialect": out_dialect,
        "columns": out.get("columns", []),
        "rows": out.get("rows", []),
        "message": msg,
        "error": out.get("error", ""),
        "blocked": bool(out.get("blocked", False)),
        "retried": out.get("retried", False),
        "provider": prov,
        "model": mod,
        "latency_ms": latency_ms,
    }

    if req.chat_id or req.save_chat:
        owner_id = _get_chat_owner_id(request)
        cid, ctitle = _ensure_conversation(owner_id, req.chat_id, ds_id, req.dialect.lower().strip(), q_clean)
        resp_payload["chat_id"] = cid
        resp_payload["chat_title"] = ctitle
        _append_chat_exchange(owner_id, cid, q_clean, resp_payload)

    return resp_payload


FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")
FRONTEND_ASSETS = os.path.join(FRONTEND_DIST, "assets")
if os.path.isdir(FRONTEND_ASSETS):
    app.mount("/assets", StaticFiles(directory=FRONTEND_ASSETS), name="frontend-assets")


def _serve_spa():
    index_file = os.path.join(FRONTEND_DIST, "index.html")
    if os.path.isfile(index_file):
        return FileResponse(index_file)
    return HTMLResponse(
        "<html><body style='background:#050507;color:#f5f5f7;font-family:system-ui;padding:40px'>"
        "<h2>LexiconSQL Frontend Not Built Yet</h2>"
        "<p>Run <code>cd frontend && npm install && npm run build</code> and refresh.</p>"
        "</body></html>",
        status_code=503,
    )


@app.get("/", include_in_schema=False)
@app.get("/login", include_in_schema=False)
@app.get("/workspace", include_in_schema=False)
@app.get("/app", include_in_schema=False)
def serve_frontend():
    return _serve_spa()
