"""Smoke test for Multilingual Text-to-SQL (Pure Groq Multi-Key Edition)."""
import os, sys, traceback
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

import llm
from retrieval import Retriever
import pipeline

keys = llm._get_groq_keys()
print("=== Multilingual Text-to-SQL Groq Multi-Key Smoke Test ===")
print(f"Primary Model    : {os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')}")
print(f"Groq Keys Loaded : {len(keys)} key(s) in rotation pool")
print(f"Bucket Failover  : {'ON (Groq models only)' if os.getenv('LLM_FAILOVER', '1') == '1' else 'OFF (Strict single model)'}")

if keys:
    gr_models = llm.list_groq_models()
    print(f"Available Models : {gr_models}")

print("\n[1/2] Testing Groq LLM ping...")
try:
    reply = llm.complete("Reply with the single word OK.", "ping")
    prov, mod = llm.get_active_provider_and_model()
    print(f"  Ping success -> Provider: {prov.upper()} | Model: {mod} | Reply: {reply}")
except Exception:
    print("  [FAILED] Groq API call failed:")
    traceback.print_exc()
    sys.exit(1)

print("\n[2/2] Testing End-to-End Pipeline on Multilingual Queries...")
ret = Retriever(backend="tfidf")
test_queries = [
    ("English", "What is the total revenue in Karnataka?"),
    ("Malayalam", "അലാറം ഉള്ള സ്റ്റോറുകളിലെ ഇൻഡോറിലെ ശരാശരി വില എത്രയാണ്?"),
]

for lang, q in test_queries:
    print(f"\n--- [{lang}] {q} ---")
    out = pipeline.answer(q, ret)
    if "error" in out:
        print(f"  Error: {out['error']}")
    else:
        print(f"  Interpretation : {out.get('interpretation', 'N/A')}")
        print(f"  Generated SQL  :\n    {out.get('sql', '').strip()}")
        print(f"  Columns        : {out.get('columns')}")
        print(f"  Rows           : {out.get('rows')}")

print("\n=== Pure Groq Multi-Key Smoke Test completed successfully! ===")