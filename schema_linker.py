"""Multilingual Schema Linker & Entity/Cell-Value Grounder.

Solves two core bottlenecks of production multilingual Text-to-SQL:
  1. Multi-Table Schema Pruning:
       When a database has many tables (10–100+), selects the top-K most relevant tables
       for the question (plus 1-hop foreign-key neighbors) so the LLM prompt stays compact
       and accurate.
  2. Multilingual Entity & Cell-Value Grounding (EN / HI / AR / ML / Manglish):
       Matches native-script and Romanized place names, regions, months, categories, and
       exact categorical column values against the actual database columns BEFORE SQL
       generation — emitting precise hints like:
         `city = 'Indore' (matched 'ഇൻഡോറിലെ')`
         `region = 'West' (matched 'പടിഞ്ഞാറൻ മേഖല')`
       This prevents filter-column confusion (city vs state) and cross-script misreads.
"""
from __future__ import annotations

import difflib
import re
import sqlite3
from typing import Any

# Curated multilingual aliases mapping native-script / Romanized tokens -> canonical English values.
# Only hints that ALSO exist in the target database's actual column values are emitted!
MULTILINGUAL_VALUE_ALIASES: dict[str, list[str]] = {
    # Indian Cities (commonly misread across scripts, e.g. ഇൻഡോറിലെ -> 'indoor' vs 'Indore')
    "Indore": ["ഇൻഡോർ", "ഇൻഡോറിലെ", "ഇൻഡോറിൽ", "इंदौर", "إندور", "indore", "indor"],
    "Mumbai": ["മുംബൈ", "മുംബൈയിലെ", "मुंबई", "مومباي", "mumbai", "bombay"],
    "Delhi": ["ഡൽഹി", "ദില്ലി", "दिल्ली", "دلهي", "delhi", "new delhi"],
    "Bengaluru": ["ബെംഗളൂരു", "ബാംഗ്ലൂർ", "बेंगलुरु", "बैंगलोर", "بنغالور", "bengaluru", "bangalore"],
    "Hyderabad": ["ഹൈദരാബാദ്", "हैदराबाद", "حيدر أباد", "hyderabad"],
    "Chennai": ["ചെന്നൈ", "चेन्नई", "تشيناي", "chennai", "madras"],
    "Kolkata": ["കൊൽക്കത്ത", "कोलकाता", "كلكتا", "kolkata", "calcutta"],
    "Pune": ["പൂനെ", "पुणे", "بونه", "pune"],
    "Ahmedabad": ["അഹമ്മദാബാദ്", "अहमदाबाद", "أحمد آباد", "ahmedabad"],
    "Surat": ["സൂറത്ത്", "सूरत", "سورات", "surat"],
    "Jaipur": ["ജയ്പൂർ", "जयपुर", "جايبور", "jaipur"],
    "Lucknow": ["ലഖ്നൗ", "लखनऊ", "لكناو", "lucknow"],
    "Kochi": ["കൊച്ചി", "കൊച്ചിയിലെ", "कोच्चि", "كوتشي", "kochi", "cochin"],
    "Thiruvananthapuram": ["തിരുവനന്തപുരം", "तिरुवनंतपुरम", "trivandrum"],
    "Coimbatore": ["കോയമ്പത്തൂർ", "कोयंबटूर", "coimbatore"],
    "Nagpur": ["നാഗ്പൂർ", "नागपुर", "nagpur"],
    "Bhopal": ["ഭോപ്പാൽ", "भोपाल", "bhopal"],
    "Patna": ["പട്ന", "पटना", "patna"],
    "Chandigarh": ["ചണ്ഡീഗഡ്", "चंडीगढ़", "chandigarh"],
    # Indian States
    "Kerala": ["കേരളം", "കേരളത്തിൽ", "കേരളത്തിലെ", "केरल", "كيرالا", "كيرلا", "kerala", "keralathil"],
    "Karnataka": ["കർണാടക", "കർണാടകയിൽ", "कर्नाटक", "كارناتاكا", "karnataka"],
    "Maharashtra": ["മഹാരാഷ്ട്ര", "മഹാരാഷ്ട്രയിൽ", "महाराष्ट्र", "ماهاراشترا", "maharashtra"],
    "Gujarat": ["ഗുജറാത്ത്", "ഗുജറാത്തിൽ", "गुजरात", "غوجارات", "gujarat"],
    "Tamil Nadu": ["തമിഴ്നാട്", "തമിഴ്‌നാട്", "तमिलनाडु", "تاميل نادو", "tamil nadu", "tamilnadu"],
    "Rajasthan": ["രാജസ്ഥാൻ", "राजस्थान", "راجستان", "rajasthan"],
    "Uttar Pradesh": ["ഉത്തർപ്രദേശ്", "उत्तर प्रदेश", "أوتار براديش", "uttar pradesh"],
    "Madhya Pradesh": ["മധ്യപ്രദേശ്", "मध्य प्रदेश", "ماديا براديش", "madhya pradesh"],
    "West Bengal": ["പശ്ചിമ ബംഗാൾ", "पश्चिम बंगाल", "البنغال الغربية", "west bengal"],
    "Telangana": ["തെലങ്കാന", "तेलंगाना", "تيلانغانا", "telangana"],
    "Andhra Pradesh": ["ആന്ധ്രാപ്രദേശ്", "आंध्र प्रदेश", "andhra pradesh"],
    "Punjab": ["പഞ്ചാബ്", "पंजाब", "البنجاب", "punjab"],
    "Haryana": ["ഹരിയാന", "हरियाणा", "haryana"],
    "Bihar": ["ബിഹാർ", "बिहार", "bihar"],
    "Odisha": ["ഒഡീഷ", "ओडिशा", "odisha"],
    # Regions (fixes Malayalam പടിഞ്ഞാറൻ മേഖല -> 'West' vs 'South')
    "North": ["വടക്കൻ", "വടക്കൻ മേഖല", "उत्तर", "उत्तरी", "الشمال", "الشمالية", "north", "northern", "vadakkan"],
    "South": ["തെക്കൻ", "തെക്കൻ മേഖല", "ദക്ഷിണ", "दक्षिण", "दक्षिणी", "الجنوب", "الجنوبية", "south", "southern", "thekkan"],
    "East": ["കിഴക്കൻ", "കിഴക്കൻ മേഖല", "पूर्व", "पूर्वी", "الشرق", "الشرقية", "east", "eastern", "kizhakkan"],
    "West": ["പടിഞ്ഞാറൻ", "പടിഞ്ഞാറൻ മേഖല", "പശ്ചിമ", "पश्चिम", "पश्चिमी", "الغرب", "الغربية", "west", "western", "padinjaran"],
    # Months
    "January": ["ജനുവരി", "जनवरी", "يناير", "january", "jan"],
    "February": ["ഫെബ്രുവരി", "फरवरी", "فبراير", "february", "feb"],
    "March": ["മാർച്ച്", "मार्च", "مارس", "march", "mar"],
    "April": ["ഏപ്രിൽ", "अप्रैल", "أبريل", "april", "apr"],
    "May": ["മേയ്", "മെയ്", "मई", "مايو", "may"],
    "June": ["ജൂൺ", "जून", "يونيو", "june", "jun"],
    "July": ["ജൂലൈ", "जुलाई", "يوليو", "july", "jul"],
    "August": ["ഓഗസ്റ്റ്", "अगस्त", "أغسطس", "august", "aug"],
    "September": ["സെപ്റ്റംബർ", "सितंबर", "سبتمبر", "september", "sep", "sept"],
    "October": ["ഒക്ടോബർ", "अक्टूबर", "أكتوبر", "october", "oct"],
    "November": ["നവംബർ", "नवंबर", "نوفمبر", "november", "nov"],
    "December": ["ഡിസംബർ", "दिसंबर", "ديسمبر", "december", "dec"],
    # Retail Categories & Store Attributes
    "Women": ["സ്ത്രീകൾ", "സ്ത്രീകളുടെ", "महिला", "महिलाओं", "النساء", "نسائية", "women", "womens", "ladies"],
    "Men": ["പുരുഷന്മാർ", "പുരുഷന്മാരുടെ", "पुरुष", "पुरुषों", "الرجال", "رجالية", "men", "mens"],
    "Kids": ["കുട്ടികൾ", "കുട്ടികളുടെ", "बच्चों", "बच्चे", "الأطفال", "أطفال", "kids", "children"],
    "Owned": ["സ്വന്തം", "स्वामित्व", "مملوك", "owned"],
    "Rented": ["വാടക", "കിരായ", "किराए", "مستأجر", "rented", "vadaka"],
    "Available": ["ലഭ്യമായ", "ഉള്ള", "उपलब्ध", "متاح", "available"],
    "Not Available": ["ലഭ്യമല്ലാത്ത", "ഇല്ലാത്ത", "उपलब्ध नहीं", "غير متاح", "not available"],
    # Common Domain Concepts (Hospital, E-commerce, University)
    "Cardiology": ["കാർഡിയോളജി", "ഹൃദ്രോഗ", "हृदय रोग", "أمراض القلب", "cardiology"],
    "Neurology": ["ന്യൂറോളജി", "तंत्रिका विज्ञान", "الأعصاب", "neurology"],
    "Pediatrics": ["പീഡിയാട്രിക്സ്", "बाल रोग", "طب الأطفال", "pediatrics"],
    "Orthopedics": ["ഓർത്തോപീഡിക്സ്", "हड्डी रोग", "العظام", "orthopedics"],
    "Completed": ["പൂർത്തിയായ", "पूर्ण", "مكتمل", "completed"],
    "Cancelled": ["റദ്ദാക്കിയ", "रद्द", "ملغي", "cancelled", "canceled"],
    "Pending": ["തീർപ്പാകാത്ത", "लंबित", "قيد الانتظار", "pending"],
    "Electronics": ["ഇലക്ട്രോണിക്സ്", "इलेक्ट्रॉनिक्स", "إلكترونيات", "electronics"],
    "Furniture": ["ഫർണിച്ചർ", "फर्नीचर", "أثاث", "furniture"],
    "Computer Science": ["കമ്പ്യൂട്ടർ സയൻസ്", "कंप्यूटर साइंस", "علوم الحاسوب", "computer science", "cs"],
    "Mathematics": ["ഗണിതം", "गणित", "الرياضيات", "mathematics", "math"],
    "Physics": ["ഭൗതികശാസ്ത്രം", "भौतिकी", "الفيزياء", "physics"],
}

# Multilingual table/column concept hints to aid cross-lingual multi-table pruning
CONCEPT_HINTS: dict[str, list[str]] = {
    "sales": ["വിൽപ്പന", "बिक्री", "مبيعات", "revenue", "profit", "വരുമാനം", "ലാഭം", "राजस्व", "أرباح", "vilpana"],
    "orders": ["ഓർഡർ", "ऑर्डर", "طلبات", "طلب", "order", "purchase", "revenue", "വിൽപ്പന"],
    "customers": ["ഉപഭോക്താവ്", "ഉപഭോക്താക്കൾ", "ग्राहक", "عملاء", "عميل", "customer", "buyer", "client"],
    "products": ["ഉൽപ്പന്നം", "ഉൽപ്പന്നങ്ങൾ", "उत्पाद", "منتجات", "منتج", "product", "item", "price", "വില"],
    "patients": ["രോഗി", "രോഗികൾ", "रोगी", "मरीज", "مرضى", "مريض", "patient"],
    "doctors": ["ഡോക്ടർ", "ഡോക്ടർമാർ", "डॉक्टर", "أطباء", "طبيب", "doctor", "physician"],
    "appointments": ["അപ്പോയിന്റ്മെന്റ്", "अपॉइंटमेंट", "مواعيد", "موعد", "appointment", "visit", "fee", "ഫീസ്"],
    "departments": ["വകുപ്പ്", "ഡിപ്പാർട്ട്മെന്റ്", "विभाग", "أقسام", "قسم", "department"],
    "students": ["വിദ്യാർത്ഥി", "വിദ്യാർത്ഥികൾ", "छात्र", "طلاب", "طالب", "student", "gpa"],
    "courses": ["കോഴ്സ്", "കോഴ്സുകൾ", "कोर्स", "دورات", "مقررات", "course", "credits"],
    "enrollments": ["എൻറോൾമെന്റ്", "नामांकन", "تسجيل", "enrollment", "grade", "ഗ്രേഡ്", "score"],
    "regions": ["മേഖല", "क्षेत्र", "منطقة", "مناطق", "region", "north", "south", "east", "west", "പടിഞ്ഞാറൻ", "തെക്കൻ", "വടക്കൻ", "കിഴക്കൻ"],
    "stores": ["സ്റ്റോർ", "സ്റ്റോറുകൾ", "स्टोर", "متجر", "متاجر", "فروع", "store", "branch"],
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_tokens(text: str) -> list[str]:
    """Extracts Unicode word tokens across Latin, Devanagari, Arabic, and Malayalam scripts."""
    return re.findall(r"[\w\u0900-\u097F\u0600-\u06FF\u0D00-\u0D7F]+", text.lower())


def extract_db_value_index(
    db_path: str,
    tables: list[str] | None = None,
    max_distinct_per_col: int = 80,
) -> dict[str, dict[str, list[str]]]:
    """Reads low-cardinality text column values from a read-only SQLite DB.

    Returns `{table: {column: [val1, val2, ...]}}`.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    index: dict[str, dict[str, list[str]]] = {}
    try:
        if tables is None:
            rows = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            tables = [r[0] for r in rows]

        for tbl in tables:
            col_info = con.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            tbl_map: dict[str, list[str]] = {}
            for _, col_name, col_type, _, _, _ in col_info:
                ctype = (col_type or "").upper()
                if any(t in ctype for t in ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "BOOL")):
                    continue
                vals = [
                    str(r[0]).strip()
                    for r in con.execute(
                        f'SELECT DISTINCT "{col_name}" FROM "{tbl}" WHERE "{col_name}" IS NOT NULL LIMIT ?',
                        (max_distinct_per_col + 1,),
                    ).fetchall()
                    if str(r[0]).strip()
                ]
                if 1 <= len(vals) <= max_distinct_per_col and all(len(v) <= 80 for v in vals):
                    tbl_map[col_name] = vals
            index[tbl] = tbl_map
    finally:
        con.close()
    return index


def extract_values_index_from_text(values_text: str, default_table: str = "") -> dict[str, dict[str, list[str]]]:
    """Parses a `Valid values:` text block (`col: v1, v2, ...` or `tbl.col: v1, v2`) into a value index."""
    index: dict[str, dict[str, list[str]]] = {}
    for line in values_text.splitlines():
        if ":" not in line or "(numeric range)" in line:
            continue
        lhs, rhs = line.split(":", 1)
        lhs = lhs.strip()
        if "." in lhs:
            tbl, col = lhs.split(".", 1)
        else:
            tbl, col = default_table, lhs
        vals = [v.strip() for v in rhs.split(",") if v.strip()]
        if vals:
            index.setdefault(tbl, {})[col] = vals
    return index


def ground_entities(
    question: str,
    value_index: dict[str, dict[str, list[str]]],
    max_hints: int = 8,
) -> list[dict[str, str]]:
    """Links multilingual mentions in `question` to exact `(table, column, value)` matches in the DB.

    Returns a list of dicts: `{"table": ..., "column": ..., "value": ..., "matched": ..., "method": ...}`.
    """
    q_norm = _normalize_text(question)
    q_tokens = _extract_tokens(question)
    q_token_set = set(q_tokens)

    # Build lookup of canonical English value -> list of (table, column, exact_db_value)
    canonical_map: dict[str, list[tuple[str, str, str]]] = {}
    for tbl, cols in value_index.items():
        for col, vals in cols.items():
            for v in vals:
                canonical_map.setdefault(v.lower(), []).append((tbl, col, v))

    matches: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add(tbl: str, col: str, val: str, matched: str, method: str) -> None:
        key = (tbl, col, val)
        if key not in seen_keys:
            seen_keys.add(key)
            matches.append(
                {
                    "table": tbl,
                    "column": col,
                    "value": val,
                    "matched": matched,
                    "method": method,
                }
            )

    # 1. Multilingual alias dictionary matches (exact substring for non-Latin scripts; word-boundary for Latin)
    for canonical, aliases in MULTILINGUAL_VALUE_ALIASES.items():
        targets = canonical_map.get(canonical.lower())
        if not targets:
            continue
        for alias in aliases:
            alias_l = alias.lower()
            is_latin = all(ord(ch) < 128 for ch in alias_l)
            hit = False
            if is_latin:
                if re.search(rf"(?<!\w){re.escape(alias_l)}(?!\w)", q_norm):
                    hit = True
            else:
                if alias_l in q_norm:
                    hit = True
            if hit:
                for tbl, col, exact_val in targets:
                    _add(tbl, col, exact_val, alias, "multilingual_alias")
                break

    # 2. Direct exact / case-insensitive matches for any DB value appearing in the question
    for val_l, targets in canonical_map.items():
        if len(val_l) < 3:
            continue
        if re.search(rf"(?<!\w){re.escape(val_l)}(?!\w)", q_norm):
            for tbl, col, exact_val in targets:
                _add(tbl, col, exact_val, exact_val, "exact")

    # 3. Fuzzy Latin match for typos / Romanized transliteration (e.g. "Keralam", "Maharastra", "Banglore")
    latin_tokens = [t for t in q_token_set if len(t) >= 5 and all(ord(ch) < 128 for ch in t)]
    if latin_tokens:
        db_val_keys = [k for k in canonical_map.keys() if len(k) >= 4 and " " not in k]
        for tok in latin_tokens:
            close = difflib.get_close_matches(tok, db_val_keys, n=1, cutoff=0.84)
            if close:
                best = close[0]
                if best != tok:
                    for tbl, col, exact_val in canonical_map[best]:
                        _add(tbl, col, exact_val, tok, "fuzzy")

    # Prioritize multilingual_alias & exact before fuzzy
    priority = {"multilingual_alias": 0, "exact": 1, "fuzzy": 2}
    matches.sort(key=lambda m: (priority.get(m["method"], 9), m["table"], m["column"], m["value"]))
    return matches[:max_hints]


def format_grounded_hints(matches: list[dict[str, str]]) -> str:
    """Formats entity grounding matches into a compact prompt block for the SQL LLM."""
    if not matches:
        return ""
    lines = ["Grounded entity hints (verified values in this database):"]
    for m in matches:
        col_ref = f"{m['table']}.{m['column']}" if m["table"] else m["column"]
        if m["matched"].lower() != m["value"].lower():
            lines.append(f"- {col_ref} = '{m['value']}' (matched '{m['matched']}')")
        else:
            lines.append(f"- {col_ref} = '{m['value']}'")
    return "\n".join(lines)


def prune_schema_tables(
    question: str,
    tables_meta: dict[str, dict[str, Any]],
    foreign_keys: dict[str, set[str]] | None = None,
    max_tables: int = 5,
    grounded_matches: list[dict[str, str]] | None = None,
) -> list[str]:
    """Selects the top-K most relevant tables for a multilingual question, preserving FK neighbors.

    `tables_meta` maps `table_name -> {"columns": [col1, ...], "ddl": "..."}`.
    `foreign_keys` maps `table_name -> {neighbor_table, ...}` (undirected adjacency).
    """
    all_tables = list(tables_meta.keys())
    if len(all_tables) <= max_tables:
        return all_tables

    q_norm = _normalize_text(question)
    q_tokens = set(_extract_tokens(question))
    scores: dict[str, float] = {t: 0.0 for t in all_tables}

    # Boost tables with grounded entity matches
    for m in grounded_matches or []:
        t = m.get("table", "")
        if t in scores:
            scores[t] += 5.0

    # Score direct table/column name overlap + multilingual concept hints
    for tbl, meta in tables_meta.items():
        tbl_l = tbl.lower()
        tbl_parts = set(tbl_l.split("_"))
        if tbl_l in q_norm or (tbl_parts & q_tokens):
            scores[tbl] += 4.0

        for col in meta.get("columns", []):
            col_l = col.lower()
            col_parts = set(col_l.split("_"))
            if col_l in q_norm:
                scores[tbl] += 2.5
            elif col_parts & q_tokens:
                scores[tbl] += 1.0

        for concept, keywords in CONCEPT_HINTS.items():
            if concept in tbl_l or any(concept in c.lower() for c in meta.get("columns", [])):
                for kw in keywords:
                    kw_l = kw.lower()
                    if kw_l in q_norm:
                        scores[tbl] += 3.0
                        break

    ranked = sorted(all_tables, key=lambda t: (-scores[t], t))
    selected = [t for t in ranked if scores[t] > 0][:max_tables]
    if not selected:
        selected = ranked[:max_tables]

    # Pull in 1-hop foreign-key bridge tables if budget allows
    if foreign_keys and len(selected) < max_tables:
        sel_set = set(selected)
        for t in list(selected):
            for nb in sorted(foreign_keys.get(t, set())):
                if nb in tables_meta and nb not in sel_set and len(selected) < max_tables:
                    selected.append(nb)
                    sel_set.add(nb)

    return selected


def introspect_sqlite_tables_and_fks(db_path: str) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    """Extracts table DDLs, column lists, and foreign-key adjacency graph from any SQLite DB."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    tables_meta: dict[str, dict[str, Any]] = {}
    fk_graph: dict[str, set[str]] = {}
    try:
        rows = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for name, ddl in rows:
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{name}")').fetchall()]
            tables_meta[name] = {"columns": cols, "ddl": ddl or f"CREATE TABLE {name} (...);"}
            fk_graph.setdefault(name, set())
            for fk in con.execute(f'PRAGMA foreign_key_list("{name}")').fetchall():
                ref_table = fk[2]
                fk_graph[name].add(ref_table)
                fk_graph.setdefault(ref_table, set()).add(name)
    finally:
        con.close()
    return tables_meta, fk_graph
