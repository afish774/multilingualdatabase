"""Try your own questions and read the SQL the model writes.
   python ask.py "What is the total revenue in Karnataka?"
   python ask.py            (interactive: type questions, empty line to quit)"""
import sys
from retrieval import Retriever
import pipeline
ret=Retriever(backend="e5")
def show(q):
    out=pipeline.answer(q,ret)
    if "interpretation" in out: print("\nUNDERSTOOD AS:",out["interpretation"])
    print("\nSQL :",out["sql"])
    if "error" in out: print("ERROR:",out["error"]); return
    print("COLS:",out["columns"]); [print("ROW :",r) for r in out["rows"][:8]]
    if "message" in out: print("NOTE:",out["message"])
    if len(out["rows"])>8: print(f"... {len(out['rows'])} rows")
if len(sys.argv)>1: show(" ".join(sys.argv[1:]))
else:
    while True:
        q=input("\nQuestion> ").strip()
        if not q: break
        show(q)
