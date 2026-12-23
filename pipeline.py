"""question (EN/HI/AR/ML) -> retrieve examples -> Cloud LLM writes SQLite -> validate -> run (one retry on error).
Also: tells the user when a place/value is not in the data, or when a query returns no rows."""
import re, sqlite3
import safety, llm, schema_linker
from retrieval import Retriever

SCHEMA = open("schema_prompt.txt", encoding="utf-8").read()


def _values(db="zudio.db"):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for col in ["state", "city", "category", "clothing_type", "month", "store_type"]:
        vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM zudio_sales ORDER BY 1")]
        out.append(f"{col}: " + ", ".join(vals))
    con.close()
    return "\n".join(out)


VALUES = _values()
_ZUDIO_VALUE_INDEX = schema_linker.extract_db_value_index("zudio.db")

SYSTEM = (
    "You convert a user question, written in English, Hindi, Arabic, Malayalam (or Manglish/Romanized Malayalam), into ONE read-only SQLite query.\n"
    "Rules: output only the SQL; SELECT only; use only the tables and columns in the schema; column values are in English "
    "(translate place names, months, categories and clothing types to the English values below); 'revenue' means SUM(revenue); "
    "'number of sales' means COUNT(*).\n"
    "Definitions: 'category' = the column category (Women/Men/Kids); 'clothing type/item' = the column clothing_type. "
    "'profit' (or عوائد ربحية إجمالية / أرباح / ലാഭം / मुनाफ़ा / शुद्ध लाभ) = SUM(sales_profit); 'revenue/sales amount' = SUM(revenue). "
    "Words like earnings or income are ambiguous: prefer SUM(revenue) unless profit/शुद्ध लाभ/मुनाफ़ा/ലാഭം/أرباح is mentioned. "
    "'units / pieces / items sold / quantity' = SUM(quantity).\n"
    "Margin rule: ONLY compute profit margin/rate (SUM(sales_profit)/SUM(revenue)) when the question EXPLICITLY asks for "
    "'margin', 'profit rate', 'percentage', or 'ratio'. Otherwise, for total/average profit questions, always use SUM(sales_profit).\n"
    "When comparing with an average (e.g. above-average total profit or above-average sales), compute the average over the SAME grouping "
    "that you list (same column in outer GROUP BY and inner subquery GROUP BY, e.g. HAVING SUM(sales_profit) > (SELECT AVG(t) FROM (SELECT SUM(sales_profit) AS t FROM zudio_sales GROUP BY store_number))).\n"
    "Column selection rules:\n"
    "1. If the question explicitly lists the columns wanted (for example in parentheses), return EXACTLY those columns in that order.\n"
    "2. Otherwise, for ranking questions (which / top / highest / lowest / most / least), return the label column(s) followed by "
    "the measure used to rank, e.g. SELECT clothing_type, SUM(quantity) ... ORDER BY SUM(quantity) DESC LIMIT 1.\n"
    "3. For 'what percentage / share / proportion of sales' questions, return a number from 0 to 100: ROUND(100.0 * part / whole, 2).\n"
    "Multilingual & Manglish Glossary:\n"
    "- Manglish superlatives: 'ettavum kuravu' = lowest (ORDER BY ... ASC LIMIT 1); 'ettavum kooduthal' / 'ettavum valiya' = highest (ORDER BY ... DESC LIMIT 1).\n"
    "- Malayalam: 'ഏറ്റവും കുറവ്' / 'കുറഞ്ഞ' = lowest (ASC); 'ഏറ്റവും കൂടുതൽ' / 'ഉയർന്ന' = highest (DESC); 'വസ്ത്ര ഇനങ്ങൾ' = clothing_type; 'വിഭാഗം' = category.\n"
    "- Arabic: 'أقل' / 'الأضعف' / 'أدنى' = lowest (ASC); 'أعلى' / 'الأكثر' / 'تفوق' = highest / exceeds; 'الفروع' / 'المتاجر' = store_number.\n"
    "Begin the output with ONE SQL comment line: -- Interpreted as: <one short sentence in English describing how you understood the question>\n"
    "IMPORTANT: the only valid values for these columns are listed below. If the question mentions a place, month, category or "
    "clothing type that is NOT in these lists (for example a city outside the data), do not invent a filter. "
    "Output exactly: SELECT 'UNKNOWN_VALUE: <the value from the question>' AS message;\n\n"
    "Valid values:\n" + VALUES + "\n\n" + SCHEMA
)


def build_prompt(question, examples, error=None, bad_sql=None, grounded_hints=""):
    ex = "\n\n".join(f"Question: {q}\nSQL: {s}" for _, q, s in examples)
    hint_block = f"{grounded_hints}\n\n" if grounded_hints else ""
    p = (
        f"Similar solved examples:\n\n{ex}\n\n{hint_block}Now answer this one.\nQuestion: {question}\nSQL:"
        if examples
        else f"{hint_block}Answer this question.\nQuestion: {question}\nSQL:"
    )
    if error:
        p += f"\n\nYour previous SQL failed.\nSQL: {bad_sql}\nError: {error}\nWrite a corrected query."
    return p


def answer(question, retriever, db="zudio.db", k=6, provider=None):
    ex = retriever.search(question, k=k)
    val_index = _ZUDIO_VALUE_INDEX if db == "zudio.db" else schema_linker.extract_db_value_index(db)
    grounded_matches = schema_linker.ground_entities(question, val_index)
    hints = schema_linker.format_grounded_hints(grounded_matches)
    try:
        sql = llm.complete(SYSTEM, build_prompt(question, ex, grounded_hints=hints), provider)
    except Exception as e:
        return {"sql": "", "error": f"LLM_ERROR: {e}"}

    for attempt in range(2):
        try:
            cols, rows = safety.run(sql, db)
            res = {
                "sql": sql,
                "columns": cols,
                "rows": rows,
                "retried": attempt == 1,
                "grounded_entities": grounded_matches,
            }
            m = re.search(r"--\s*Interpreted as:\s*(.+)", sql)
            if m:
                res["interpretation"] = m.group(1).strip()
            if cols == ["message"] and rows and str(rows[0][0]).startswith("UNKNOWN_VALUE"):
                val = str(rows[0][0]).split(":", 1)[1].strip()
                res["message"] = (
                    f"I couldn't find '{val}' in the data. Check the spelling, or ask about a city, state, "
                    f"month, category or clothing type that exists in the dataset."
                )
            elif not rows or all(v is None for r in rows for v in r):
                res["message"] = "The query ran correctly but returned no rows, so there is no data matching that question."
            return res
        except safety.SecurityBlockedSQL as e:
            return {"sql": sql, "error": f"BLOCKED_BY_GUARD: {e}", "blocked": True, "retried": False}
        except Exception as e:
            if attempt == 1:
                return {"sql": sql, "error": str(e)}
            try:
                sql = llm.complete(SYSTEM, build_prompt(question, ex, str(e), sql, grounded_hints=hints), provider)
            except Exception as llm_err:
                return {"sql": sql, "error": f"LLM_RETRY_ERROR: {llm_err}"}