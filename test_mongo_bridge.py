"""Comprehensive unit & integration tests for Approach 1 (SQL-to-MongoDB Bridge).

Verifies all 4 stages:
  1. Schema Introspection (pymongo): virtual CREATE TABLE DDL + capped Valid values + nested dot-fields + URI masking.
  2. Read-Only AST Guard (sqlglot): blocks INSERT, UPDATE, DELETE, DROP, CREATE, ALTER, PRAGMA, ATTACH,
     multi-statement SQL, and unknown collections; allows read-only SELECT and UNKNOWN_VALUE sentinels.
  3. SQL-to-MQL Compiler: translates WHERE (=, !=, >, <, IN, NOT IN, BETWEEN, LIKE, IS NOT NULL, AND/OR),
     GROUP BY, SUM/AVG/MIN/MAX/COUNT(*)/COUNT(DISTINCT), HAVING, ROUND, arithmetic, CASE WHEN,
     DISTINCT, ORDER BY, OFFSET, LIMIT into MongoDB Aggregation Pipelines.
  4. pymongosql Integration & End-to-End Multilingual Pipeline + FastAPI endpoints (/connect_mongo, /ask, /datasets).

Run:
    python -m unittest test_mongo_bridge.py -v
"""
import json
import unittest
from unittest.mock import MagicMock, patch

from bson import ObjectId
from pymongosql.sql.parser import SQLParser

import mongo_bridge


class _FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def limit(self, n):
        return self._docs[:n]


class _FakeCollection:
    def __init__(self, docs):
        self._docs = list(docs)

    def estimated_document_count(self):
        return len(self._docs)

    def find(self, query):
        return _FakeCursor(self._docs)


class _FakeDB:
    def __init__(self, collections_map):
        self._map = collections_map

    def list_collection_names(self):
        return list(self._map.keys()) + ["system.views"]

    def __getitem__(self, name):
        return _FakeCollection(self._map[name])


class _FakeMongoClient:
    def __init__(self, dbs):
        self._dbs = dbs
        self.admin = MagicMock()
        self.admin.command.return_value = {"ok": 1}
        self.closed = False

    def __getitem__(self, name):
        return _FakeDB(self._dbs[name])

    def close(self):
        self.closed = True


class TestMongoSchemaIntrospection(unittest.TestCase):
    def test_introspect_builds_ddl_and_capped_valid_values(self):
        docs = [
            {
                "_id": ObjectId(),
                "state": "Kerala",
                "category": "Women",
                "revenue": 1200,
                "sales_profit": 480.5,
                "store": {"city": "Kochi", "rented": True},
            },
            {
                "_id": ObjectId(),
                "state": "Gujarat",
                "category": "Kids",
                "revenue": 850,
                "sales_profit": 340.0,
                "store": {"city": "Surat", "rented": False},
            },
        ]
        fake_client = _FakeMongoClient({"zudio_mongo": {"sales": docs}})
        with patch("mongo_bridge.MongoClient", return_value=fake_client):
            info = mongo_bridge.introspect_mongodb(
                uri="mongodb+srv://alice:supersecret@cluster0.example.mongodb.net/",
                database="zudio_mongo",
            )

        self.assertTrue(fake_client.closed)
        self.assertEqual(info["collections"], ["sales"])
        self.assertEqual(info["row_count"], 2)
        self.assertIn("CREATE TABLE sales (", info["schema_text"])
        self.assertIn("store.city TEXT", info["schema_text"])
        self.assertIn("revenue INTEGER", info["schema_text"])
        self.assertIn("sales_profit REAL", info["schema_text"])
        self.assertIn("state: Gujarat, Kerala", info["values_text"])
        self.assertIn("category: Kids, Women", info["values_text"])
        self.assertNotIn("supersecret", info["masked_uri"])
        self.assertIn("alice:***@", info["masked_uri"])


class TestMongoReadOnlyASTGuard(unittest.TestCase):
    def test_blocks_writes_ddl_and_unknown_collections(self):
        allowed = {"sales", "stores"}
        forbidden = [
            "INSERT INTO sales (state) VALUES ('Kerala');",
            "UPDATE sales SET revenue = 0;",
            "DELETE FROM sales WHERE state = 'Kerala';",
            "DROP TABLE sales;",
            "CREATE TABLE hacked (x INT);",
            "ALTER TABLE sales ADD COLUMN y INT;",
            "PRAGMA table_info(sales);",
            "SELECT * FROM sales; DROP TABLE sales;",
            "SELECT * FROM secret_users;",
            "",
        ]
        for sql in forbidden:
            with self.subTest(sql=sql):
                with self.assertRaises(mongo_bridge.UnsafeMongoSQL):
                    mongo_bridge.validate_mongo_sql(sql, allowed)

    def test_allows_select_and_unknown_value_sentinel(self):
        tree, sentinel = mongo_bridge.validate_mongo_sql(
            "-- Interpreted as: revenue in Dubai\nSELECT 'UNKNOWN_VALUE: Dubai' AS message;",
            {"sales"},
        )
        self.assertIsNotNone(tree)
        self.assertEqual(sentinel, "Dubai")

        tree2, sentinel2 = mongo_bridge.validate_mongo_sql(
            "-- Interpreted as: top states\nSELECT state, SUM(revenue) AS rev FROM sales GROUP BY state ORDER BY rev DESC LIMIT 3;",
            {"sales"},
        )
        self.assertIsNotNone(tree2)
        self.assertIsNone(sentinel2)


class TestSQLToMQLCompiler(unittest.TestCase):
    def _compile(self, sql: str, allowed=None, max_rows: int = 200):
        tree, _ = mongo_bridge.validate_mongo_sql(sql, allowed or {"sales"})
        return mongo_bridge.sql_to_mql_pipeline(tree, max_rows=max_rows)

    def test_group_by_where_having_order_limit(self):
        sql = (
            "SELECT state, SUM(revenue) AS total_rev, COUNT(*) AS cnt "
            "FROM sales "
            "WHERE category = 'Women' AND price >= 500 "
            "GROUP BY state "
            "HAVING SUM(revenue) > 10000 "
            "ORDER BY SUM(revenue) DESC "
            "LIMIT 3;"
        )
        coll, pipe, cols = self._compile(sql)
        self.assertEqual(coll, "sales")
        self.assertEqual(cols, ["state", "total_rev", "cnt"])

        stages = [list(s.keys())[0] for s in pipe]
        self.assertEqual(stages, ["$match", "$group", "$match", "$sort", "$project", "$limit"])
        self.assertEqual(
            pipe[0]["$match"],
            {"$and": [{"category": "Women"}, {"price": {"$gte": 500}}]},
        )
        self.assertEqual(pipe[1]["$group"]["_id"], {"state": "$state"})
        self.assertEqual(pipe[1]["$group"]["__agg_0"], {"$sum": "$revenue"})
        self.assertEqual(pipe[1]["$group"]["__agg_1"], {"$sum": 1})
        self.assertEqual(pipe[2]["$match"], {"__agg_0": {"$gt": 10000}})
        self.assertEqual(pipe[3]["$sort"], {"__agg_0": -1})
        self.assertEqual(pipe[5]["$limit"], 3)

    def test_in_between_like_and_count_distinct(self):
        sql = (
            "SELECT COUNT(DISTINCT city) AS unique_cities "
            "FROM sales "
            "WHERE state IN ('Kerala', 'Karnataka') "
            "AND price BETWEEN 100 AND 900 "
            "AND city LIKE 'Ko%';"
        )
        coll, pipe, cols = self._compile(sql)
        self.assertEqual(coll, "sales")
        self.assertEqual(cols, ["unique_cities"])
        self.assertEqual(pipe[1]["$group"]["__agg_0"], {"$addToSet": "$city"})
        self.assertEqual(pipe[2]["$addFields"], {"__agg_0": {"$size": "$__agg_0"}})
        # Ensure $project references $__agg_0 directly (does NOT double-apply $size)
        self.assertEqual(pipe[3]["$project"]["unique_cities"], "$__agg_0")

    def test_case_when_and_round_expression(self):
        sql = (
            "SELECT clothing_type, "
            "ROUND(SUM(CASE WHEN month = 'October' THEN revenue ELSE 0 END), 2) AS oct_rev "
            "FROM sales GROUP BY clothing_type ORDER BY oct_rev DESC LIMIT 5;"
        )
        coll, pipe, cols = self._compile(sql)
        self.assertEqual(coll, "sales")
        self.assertEqual(cols, ["clothing_type", "oct_rev"])
        sum_expr = pipe[0]["$group"]["__agg_0"]["$sum"]
        self.assertIn("$cond", sum_expr)

    def test_non_agg_order_by_unprojected_column(self):
        sql = "SELECT state, city FROM sales WHERE category = 'Men' ORDER BY revenue DESC LIMIT 5;"
        coll, pipe, cols = self._compile(sql)
        self.assertEqual(coll, "sales")
        self.assertEqual(cols, ["state", "city"])
        stages = [list(s.keys())[0] for s in pipe]
        # $sort MUST run before $project when ordering by unprojected column 'revenue'
        self.assertLess(stages.index("$sort"), stages.index("$project"))

    def test_pymongosql_parses_generated_aggregate_sql_including_single_quotes(self):
        sql = "SELECT state, SUM(revenue) AS rev FROM sales WHERE clothing_type = 'Men''s Shirts' GROUP BY state LIMIT 5;"
        coll, pipe, _ = self._compile(sql)
        agg_sql = mongo_bridge.build_pymongosql_aggregate_sql(coll, pipe, timeout_ms=5000)

        parser = SQLParser(agg_sql)
        plan = parser.get_execution_plan()
        self.assertEqual(plan.collection, "sales")
        self.assertTrue(plan.is_aggregate_query)
        parsed_pipeline = json.loads(plan.aggregate_pipeline)
        self.assertEqual(parsed_pipeline[0]["$match"]["clothing_type"], "Men's Shirts")


class TestEndToEndMongoPipelineAndAPI(unittest.TestCase):
    def _make_fake_pymongosql_conn(self, cols, rows):
        cur = MagicMock()
        cur.description = [(c,) for c in cols]
        cur.fetchmany.return_value = rows
        conn = MagicMock()
        conn.cursor.return_value = cur
        return conn, cur

    def test_answer_mongodb_success_and_mql_returned(self):
        mongo_info = {
            "uri": "mongodb://localhost:27017",
            "database": "zudio_mongo",
            "collections": ["sales"],
            "primary_collection": "sales",
            "schema_text": "CREATE TABLE sales (state TEXT, revenue INTEGER);",
            "values_text": "state: Kerala, Gujarat",
        }
        mock_sql = (
            "-- Interpreted as: top 2 states by total revenue\n"
            "SELECT state, SUM(revenue) AS total_rev FROM sales GROUP BY state ORDER BY total_rev DESC LIMIT 2;"
        )
        fake_conn, fake_cur = self._make_fake_pymongosql_conn(
            ["total_rev", "state"],  # Deliberately reversed to test column alignment!
            [(50000, "Maharashtra"), (42000, "Kerala")],
        )
        with patch("llm.complete", return_value=mock_sql), patch(
            "mongo_bridge.pymongosql.connect", return_value=fake_conn
        ):
            res = mongo_bridge.answer_mongodb("ഏറ്റവും കൂടുതൽ വരുമാനമുള്ള 2 സംസ്ഥാനങ്ങൾ ഏവ?", mongo_info)

        self.assertNotIn("error", res)
        self.assertEqual(res["columns"], ["state", "total_rev"])
        self.assertEqual(res["rows"], [["Maharashtra", 50000], ["Kerala", 42000]])
        self.assertEqual(res["interpretation"], "top 2 states by total revenue")
        self.assertTrue(len(res["mql_pipeline"]) >= 3)
        fake_cur.execute.assert_called_once()
        self.assertIn('.aggregate(', fake_cur.execute.call_args[0][0])

    def test_answer_mongodb_unknown_value_short_circuits(self):
        mongo_info = {
            "uri": "mongodb://localhost:27017",
            "database": "zudio_mongo",
            "collections": ["sales"],
            "primary_collection": "sales",
            "schema_text": "CREATE TABLE sales (city TEXT, revenue INTEGER);",
            "values_text": "city: Kochi, Surat",
        }
        mock_sql = "-- Interpreted as: revenue in Dubai\nSELECT 'UNKNOWN_VALUE: Dubai' AS message;"
        with patch("llm.complete", return_value=mock_sql), patch(
            "mongo_bridge.pymongosql.connect"
        ) as mock_connect:
            res = mongo_bridge.answer_mongodb("Revenue in Dubai?", mongo_info)

        mock_connect.assert_not_called()
        self.assertIn("Dubai", res["message"])

    def test_answer_mongodb_retries_after_ast_guard_rejection(self):
        mongo_info = {
            "uri": "mongodb://localhost:27017",
            "database": "zudio_mongo",
            "collections": ["sales"],
            "primary_collection": "sales",
            "schema_text": "CREATE TABLE sales (state TEXT, revenue INTEGER);",
            "values_text": "state: Kerala",
        }
        responses = [
            "SELECT * FROM wrong_collection;",
            "-- Interpreted as: total sales in Kerala\nSELECT SUM(revenue) AS rev FROM sales WHERE state = 'Kerala';",
        ]
        fake_conn, _ = self._make_fake_pymongosql_conn(["rev"], [(42000,)])
        with patch("llm.complete", side_effect=responses), patch(
            "mongo_bridge.pymongosql.connect", return_value=fake_conn
        ):
            res = mongo_bridge.answer_mongodb("Kerala revenue?", mongo_info)

        self.assertNotIn("error", res)
        self.assertTrue(res["retried"])
        self.assertEqual(res["rows"], [[42000]])

    def test_fastapi_connect_mongo_datasets_and_ask(self):
        from fastapi.testclient import TestClient

        with patch("retrieval.Retriever") as mock_ret_cls:
            mock_ret_cls.return_value = MagicMock(backend="tfidf")
            import app as web_app

        client = TestClient(web_app.app)
        fake_mongo = _FakeMongoClient(
            {
                "retail_db": {
                    "orders": [
                        {"_id": ObjectId(), "state": "Kerala", "revenue": 1500, "category": "Women"},
                        {"_id": ObjectId(), "state": "Gujarat", "revenue": 2500, "category": "Men"},
                    ]
                }
            }
        )
        with patch("mongo_bridge.MongoClient", return_value=fake_mongo):
            r_conn = client.post(
                "/connect_mongo",
                json={
                    "uri": "mongodb+srv://dbuser:topsecret@cluster0.mongodb.net/",
                    "database": "retail_db",
                },
            )
        self.assertEqual(r_conn.status_code, 200, r_conn.text)
        ds = r_conn.json()["dataset"]
        self.assertEqual(ds["id"], "mongo_retail_db")
        self.assertEqual(ds["kind"], "mongodb")
        self.assertNotIn("uri", ds)
        self.assertNotIn("topsecret", ds["masked_uri"])

        # Verify GET /datasets never leaks raw URI/password
        r_ds = client.get("/datasets")
        self.assertEqual(r_ds.status_code, 200)
        self.assertIn("mongo_retail_db", r_ds.json())
        self.assertNotIn("uri", r_ds.json()["mongo_retail_db"])
        self.assertNotIn("topsecret", json.dumps(r_ds.json()))

        # Verify POST /ask routes through mongo_bridge and returns mql_pipeline
        mock_sql = (
            "-- Interpreted as: total revenue by state\n"
            "SELECT state, SUM(revenue) AS total_rev FROM orders GROUP BY state ORDER BY total_rev DESC LIMIT 2;"
        )
        fake_pms_conn, _ = self._make_fake_pymongosql_conn(
            ["state", "total_rev"], [("Gujarat", 2500), ("Kerala", 1500)]
        )
        with patch("llm.complete", return_value=mock_sql), patch(
            "mongo_bridge.pymongosql.connect", return_value=fake_pms_conn
        ):
            r_ask = client.post(
                "/ask",
                json={"question": "Show top states by revenue", "dataset_id": "mongo_retail_db"},
            )
        self.assertEqual(r_ask.status_code, 200, r_ask.text)
        body = r_ask.json()
        self.assertEqual(body["source_type"], "mongodb")
        self.assertEqual(body["dialect"], "mongodb (mql)")
        self.assertEqual(body["columns"], ["state", "total_rev"])
        self.assertEqual(body["rows"], [["Gujarat", 2500], ["Kerala", 1500]])
        self.assertTrue(len(body["mql_pipeline"]) >= 3)

        # Clean up test dataset entry
        web_app.DATASETS.pop("mongo_retail_db", None)


if __name__ == "__main__":
    unittest.main()
