"""Read-only SQL guard: parse, allow only one SELECT on known tables, run on a read-only connection."""
import sqlite3, time
import sqlglot
from sqlglot import exp
ALLOWED_TABLES={"zudio_sales","state_regions"}
FORBIDDEN=(exp.Insert,exp.Update,exp.Delete,exp.Drop,exp.Create,exp.Alter,exp.Command,exp.Pragma,exp.Attach,exp.Merge)
class UnsafeSQL(ValueError): pass
class SecurityBlockedSQL(UnsafeSQL): pass
def validate(sql:str)->str:
    sql=sql.strip().rstrip(";").strip()
    if not sql: raise UnsafeSQL("empty query")
    try: trees=sqlglot.parse(sql,read="sqlite")
    except Exception as e: raise UnsafeSQL(f"cannot parse: {e}")
    if len(trees)>1: raise SecurityBlockedSQL("exactly one statement allowed")
    if len(trees)!=1 or trees[0] is None: raise UnsafeSQL("exactly one statement allowed")
    t=trees[0]
    if isinstance(t,FORBIDDEN) or t.find(*FORBIDDEN): raise SecurityBlockedSQL("write/DDL statements are not allowed")
    if not isinstance(t,(exp.Select,exp.Subquery,exp.Union,exp.With)) and not t.find(exp.Select):
        raise SecurityBlockedSQL("only SELECT is allowed")
    tables={x.name for x in t.find_all(exp.Table)}
    ctes={c.alias for c in t.find_all(exp.CTE)}
    bad=tables-ALLOWED_TABLES-ctes
    if bad: raise UnsafeSQL(f"unknown tables: {sorted(bad)}")
    return sql
def run(sql:str,db_path:str="zudio.db",max_rows:int=200,timeout_s:float=5.0):
    sql=validate(sql)
    con=sqlite3.connect(f"file:{db_path}?mode=ro",uri=True)
    start=time.time()
    con.set_progress_handler(lambda: 1 if time.time()-start>timeout_s else 0,10000)
    try:
        cur=con.execute(sql); cols=[d[0] for d in cur.description]; rows=cur.fetchmany(max_rows)
    finally: con.close()
    return cols,rows
