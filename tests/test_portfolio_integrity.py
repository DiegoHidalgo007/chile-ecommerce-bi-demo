# -*- coding: utf-8 -*-
"""
Suite automatizada de pruebas de integridad, privacidad, SQL y Machine Learning.
Ejecutable con: pytest -v  (o python -m unittest discover -s tests -v)
"""

import re
import sys
import unittest
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
SQL_FILE = ROOT / "sql" / "analytics_queries.sql"

sys.path.insert(0, str(ROOT))
from src.text_normalizer import normalize_text, TYPO_DICTIONARY, REJECTED_FALSE_POSITIVES


class TestPortfolioIntegrity(unittest.TestCase):
    def test_star_schema_referential_integrity(self):
        fact = pd.read_csv(DATA_DIR / "fact_ventas_anon.csv")
        d_cal = pd.read_csv(DATA_DIR / "dim_calendario.csv")
        d_can = pd.read_csv(DATA_DIR / "dim_canal.csv")
        d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")

        self.assertEqual(len(fact), 9577)
        self.assertEqual(len(d_prd), 2231)
        self.assertEqual(len(d_can), 6)
        self.assertEqual(len(d_cal), 761)

        # Cero claves huerfanas en el Modelo Estrella
        self.assertTrue(set(fact["fecha_key"]).issubset(set(d_cal["fecha_key"])))
        self.assertTrue(set(fact["sk_canal"]).issubset(set(d_can["sk_canal"])))
        self.assertTrue(set(fact["sk_producto"]).issubset(set(d_prd["sk_producto"])))

    def test_privacy_and_commercial_masking(self):
        forbidden = ["tye", "tyemotos", "paula", "escobar", "siempre chile", "amway", "nutrilite", "bodegachinito"]
        for csv_path in DATA_DIR.glob("*.csv"):
            txt = csv_path.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in forbidden:
                self.assertIsNone(
                    re.search(rf"\b{re.escape(tok)}\b", txt),
                    f"Privacy violation: '{tok}' found in {csv_path.name}",
                )

        # Si es el repo publico blindado, validar que 100% de los SKUs sigan SKU-XXXX
        d_prd = pd.read_csv(DATA_DIR / "dim_producto_anon.csv")
        if str(d_prd["producto_normalizado"].iloc[0]).startswith("SKU-"):
            bad = d_prd[~d_prd["producto_normalizado"].str.match(r"^SKU-\d{4}$")]
            self.assertEqual(len(bad), 0, f"Unmasked SKUs found: {len(bad)}")

    def test_duckdb_sql_queries_execute(self):
        con = duckdb.connect()
        for tbl, fname in [
            ("fact_ventas", "fact_ventas_anon.csv"),
            ("dim_calendario", "dim_calendario.csv"),
            ("dim_canal", "dim_canal.csv"),
            ("dim_producto", "dim_producto_anon.csv"),
        ]:
            con.execute(f"CREATE VIEW {tbl} AS SELECT * FROM read_csv_auto('{(DATA_DIR / fname).as_posix()}')")

        raw_sql = SQL_FILE.read_text(encoding="utf-8")
        queries = [q.strip() for q in raw_sql.split(";") if q.strip() and "SELECT" in q.upper()]
        self.assertEqual(len(queries), 5)
        for idx, q in enumerate(queries, start=1):
            res = con.execute(q).df()
            self.assertGreater(len(res), 0, f"SQL Query {idx} returned empty result")

    def test_text_normalizer_accuracy_and_zero_false_positives(self):
        self.assertGreaterEqual(len(TYPO_DICTIONARY), 75)
        self.assertEqual(normalize_text("Pisicna 61 Cm"), "piscina 61 cm")
        self.assertEqual(normalize_text("Pack Depiladopr Yes Faci"), "pack depilador yes facial")
        self.assertEqual(normalize_text("Paralnte Microfno Bluetooh"), "parlante microfono bluetooth")
        self.assertEqual(normalize_text("Masajedor Cervical"), "masajeador cervical")
        self.assertEqual(normalize_text("Bicileta 29"), "bicicleta 29")

        # Verificar CERO falsos positivos en palabras validas parecidas
        for valid_word, wrong_target in REJECTED_FALSE_POSITIVES:
            self.assertEqual(
                normalize_text(valid_word),
                valid_word,
                f"False positive corrupted '{valid_word}' into '{wrong_target}'",
            )

    def test_ml_artifacts_schemas_and_bounds(self):
        km = pd.read_csv(DATA_DIR / "productos_clusters_kmeans.csv")
        self.assertEqual(len(km), 2231)
        self.assertEqual(km[km["cluster_id"] >= 0]["cluster_id"].nunique(), 4)

        rk = pd.read_csv(DATA_DIR / "catalogo_scoring_riesgo_ml.csv")
        probs = rk["prob_riesgo_ml"].dropna()
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        nlp = pd.read_csv(DATA_DIR / "otros_reclasificados_nlp.csv")
        self.assertTrue(((nlp["confianza_nlp"] >= 0.0) & (nlp["confianza_nlp"] <= 1.0)).all())

        fc = pd.read_csv(DATA_DIR / "pronostico_demanda_h2_2025.csv")
        self.assertEqual(len(fc), 42)
        self.assertTrue((fc["ordenes_p10_conservador"] <= fc["ordenes_p50_base"]).all())
        self.assertTrue((fc["ordenes_p50_base"] <= fc["ordenes_p90_seguridad"]).all())


if __name__ == "__main__":
    unittest.main()
