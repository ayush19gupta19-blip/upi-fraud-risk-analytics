import sqlite3
import unittest
from pathlib import Path

import load_path  # noqa: F401

from src.sql_queries import load_named_queries, set_read_only_authorizer


class SqlQueriesTests(unittest.TestCase):
    def test_load_named_queries_from_analysis_sql(self):
        sql_path = Path(__file__).resolve().parents[1] / "sql" / "analysis.sql"
        queries = load_named_queries(sql_path)

        self.assertEqual(len(queries), 5)
        self.assertTrue(
            all(stmt.lstrip().upper().startswith(("SELECT", "WITH")) for stmt in queries.values())
        )
        self.assertIn("1. Merchant Category Volume & Total Spend", queries)
        self.assertTrue(any("Velocity" in title for title in queries))


    def test_read_only_authorizer_allows_select_and_denies_mutations(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE tx (id INTEGER)")
        conn.execute("INSERT INTO tx VALUES (1)")
        set_read_only_authorizer(conn)

        self.assertEqual(conn.execute("SELECT COUNT(*) FROM tx").fetchone(), (1,))
        for statement in (
            "INSERT INTO tx VALUES (2)",
            "UPDATE tx SET id = 2",
            "DELETE FROM tx",
            "CREATE TABLE other (id INTEGER)",
            "WITH x AS (SELECT 1) DELETE FROM tx WHERE id IN (SELECT * FROM x)",
            "PRAGMA table_info(tx)",
        ):
            with self.subTest(statement=statement), self.assertRaises(sqlite3.DatabaseError):
                conn.execute(statement)


if __name__ == "__main__":
    unittest.main()
