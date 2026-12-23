"""Automated tests for Top-1% upgrades:
  1. Multilingual Schema Linker & Entity Grounder (fixes Malayalam ഇൻഡോറിലെ -> city='Indore'
     and പടിഞ്ഞാറൻ മേഖല -> region='West', plus multi-table FK-aware schema pruning).
  2. Unseen Cross-Schema Multi-Table Multilingual Benchmark (45 queries, 3 DBs, 5 languages).
  3. Production Security & Architecture in app.py:
       - MongoDB (MQL) dialect transpilation & graceful fallback on JOIN queries
       - Per-session dataset isolation via X-Session-Id (Session B cannot see or query Session A's data)
       - SSRF guard blocking metadata IPs & non-MongoDB schemes + ENABLE_LIVE_DB_CONNECT=0 gate
       - Telemetry & active-learning feedback loop (GET /metrics, POST /feedback)

Run:
    python -m unittest test_top1_upgrades.py -v
"""
import os
import unittest
from unittest.mock import MagicMock, patch

import cross_schema_benchmark
import mongo_bridge
import schema_linker


class TestMultilingualSchemaLinker(unittest.TestCase):
    def test_grounds_malayalam_indore_and_west_region_to_exact_columns(self):
        val_index = schema_linker.extract_db_value_index("zudio.db")

        # Previously misread as English "indoor" or filtered on state='Indore'
        m_indore = schema_linker.ground_entities(
            "അലാറം ഉള്ള സ്റ്റോറുകളിലെ ഇൻഡോറിലെ ശരാശരി വില എത്രയാണ്?", val_index
        )
        pairs_indore = {(m["table"], m["column"], m["value"]) for m in m_indore}
        self.assertIn(("zudio_sales", "city", "Indore"), pairs_indore)

        # Previously misread as region='South' instead of 'West'
        m_west = schema_linker.ground_entities(
            "പടിഞ്ഞാറൻ മേഖലയിലെ ആകെ വരുമാനം എത്രയാണ്?", val_index
        )
        pairs_west = {(m["table"], m["column"], m["value"]) for m in m_west}
        self.assertIn(("state_regions", "region", "West"), pairs_west)

    def test_prunes_large_multi_table_schema_keeping_fk_neighbors(self):
        tables_meta = {
            "customers": {"columns": ["customer_id", "city", "tier"], "ddl": ""},
            "orders": {"columns": ["order_id", "customer_id", "status", "total"], "ddl": ""},
            "products": {"columns": ["product_id", "category", "price"], "ddl": ""},
            "shipments": {"columns": ["shipment_id", "carrier"], "ddl": ""},
            "audit_logs": {"columns": ["log_id", "event_type"], "ddl": ""},
            "warehouses": {"columns": ["warehouse_id", "region"], "ddl": ""},
            "coupons": {"columns": ["coupon_id", "discount"], "ddl": ""},
        }
        fk_graph = {
            "orders": {"customers", "shipments"},
            "customers": {"orders"},
            "shipments": {"orders"},
        }
        selected = schema_linker.prune_schema_tables(
            "Completed orders from customers in Kochi",
            tables_meta,
            foreign_keys=fk_graph,
            max_tables=3,
            grounded_matches=[{"table": "customers", "column": "city", "value": "Kochi"}],
        )
        self.assertLessEqual(len(selected), 3)
        self.assertIn("customers", selected)
        self.assertIn("orders", selected)
        # 1-hop FK neighbor 'shipments' is pulled in within budget
        self.assertIn("shipments", selected)
        self.assertNotIn("audit_logs", selected)


class TestCrossSchemaBenchmark(unittest.TestCase):
    def test_all_45_unseen_multitable_gold_queries_pass(self):
        res = cross_schema_benchmark.verify_gold_queries()
        self.assertEqual(res["total"], 45)
        self.assertEqual(res["gold_verified"], 45)
        self.assertEqual(res["domains"], ["ecommerce", "hospital", "university"])
        self.assertEqual(res["languages"], ["AR", "EN", "HI", "ML", "ML_roman"])
        self.assertGreaterEqual(res["entity_grounded_queries"], 20)


class TestProductionSecurityDialectAndTelemetry(unittest.TestCase):
    def test_ssrf_guard_blocks_metadata_and_bad_schemes(self):
        bad_uris = [
            "http://169.254.169.254/latest/meta-data/",
            "mongodb://169.254.169.254:27017/admin",
            "mongodb://metadata.google.internal:27017/db",
            "file:///etc/passwd",
        ]
        for u in bad_uris:
            with self.subTest(uri=u):
                with self.assertRaises(ValueError):
                    mongo_bridge.validate_mongo_uri_safety(u)

        # Private/loopback IP blocked when block_private_hosts=True
        with self.assertRaises(ValueError):
            mongo_bridge.validate_mongo_uri_safety("mongodb://127.0.0.1:27017/db", block_private_hosts=True)
        with self.assertRaises(ValueError):
            mongo_bridge.validate_mongo_uri_safety("mongodb://10.0.0.5:27017/db", block_private_hosts=True)

        # Public Atlas SRV passes even with block_private_hosts=True
        mongo_bridge.validate_mongo_uri_safety(
            "mongodb+srv://user:pass@cluster0.example.mongodb.net/mydb",
            block_private_hosts=True,
        )

    def test_session_isolation_mql_dialect_and_telemetry(self):
        from fastapi.testclient import TestClient

        with patch("retrieval.Retriever") as mock_ret_cls:
            mock_ret_cls.return_value = MagicMock(backend="tfidf")
            import app as web_app

        client = TestClient(web_app.app)

        # 1. Session A uploads a private JSON dataset; Session B must NOT see or query it
        sample_json = b'[{"city":"Kochi","revenue":1000},{"city":"Surat","revenue":2000}]'
        r_up = client.post(
            "/upload_dataset",
            headers={"X-Session-Id": "session_alpha"},
            files={"file": ("private_alpha.json", sample_json, "application/json")},
        )
        self.assertEqual(r_up.status_code, 200, r_up.text)
        ds_id = r_up.json()["dataset"]["id"]

        ds_a = client.get("/datasets", headers={"X-Session-Id": "session_alpha"}).json()
        ds_b = client.get("/datasets", headers={"X-Session-Id": "session_beta"}).json()
        self.assertIn(ds_id, ds_a)
        self.assertNotIn(ds_id, ds_b)
        self.assertIn("zudio", ds_b)  # Shared default DB remains visible

        r_forbidden = client.post(
            "/ask",
            headers={"X-Session-Id": "session_beta"},
            json={"question": "Total revenue?", "dataset_id": ds_id},
        )
        self.assertEqual(r_forbidden.status_code, 403)

        # 2. Wire MongoDB (MQL) into Dialect dropdown cleanly on single-table query
        mock_sql = (
            "-- Interpreted as: revenue by city\n"
            "SELECT city, SUM(revenue) AS rev FROM private_alpha GROUP BY city ORDER BY rev DESC;"
        )
        with patch("llm.complete", return_value=mock_sql):
            r_mql = client.post(
                "/ask",
                headers={"X-Session-Id": "session_alpha"},
                json={"question": "Revenue by city", "dataset_id": ds_id, "dialect": "mongodb"},
            )
        self.assertEqual(r_mql.status_code, 200, r_mql.text)
        body = r_mql.json()
        self.assertEqual(body["dialect"], "mongodb (mql)")
        self.assertIn("db.private_alpha.aggregate(", body["sql"])
        self.assertEqual(body["rows"], [["Surat", 2000], ["Kochi", 1000]])

        # 3. ENABLE_LIVE_DB_CONNECT=0 blocks public /connect_mongo with 403
        with patch.dict(os.environ, {"ENABLE_LIVE_DB_CONNECT": "0"}):
            r_gate = client.post(
                "/connect_mongo",
                json={"uri": "mongodb://localhost:27017", "database": "testdb"},
            )
        self.assertEqual(r_gate.status_code, 403)

        # 4. Feedback & Metrics endpoints
        r_fb = client.post(
            "/feedback",
            headers={"X-Session-Id": "session_alpha"},
            json={"dataset_id": ds_id, "question": "Revenue by city", "sql": mock_sql, "rating": 1},
        )
        self.assertEqual(r_fb.status_code, 200)
        r_met = client.get("/metrics")
        self.assertEqual(r_met.status_code, 200)
        met = r_met.json()
        self.assertGreaterEqual(met["total_queries"], 1)
        self.assertGreaterEqual(met["feedback_positive"], 1)

        # Cleanup temporary dataset artifact
        entry = web_app.DATASETS.pop(ds_id, None)
        if entry and os.path.exists(entry["db_path"]):
            os.remove(entry["db_path"])


if __name__ == "__main__":
    unittest.main()
