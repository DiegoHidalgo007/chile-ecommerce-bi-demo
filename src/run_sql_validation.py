# -*- coding: utf-8 -*-
"""
Ejecuta las 5 consultas SQL analiticas en sql/analytics_queries.sql
directamente sobre el Modelo Estrella anonimizado usando DuckDB.
Uso: python src/run_sql_validation.py
"""

from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
SQL_FILE = ROOT / "sql" / "analytics_queries.sql"


def main():
    con = duckdb.connect(database=":memory:")
    con.execute(f"CREATE VIEW fact_ventas AS SELECT * FROM read_csv_auto('{DATA_DIR / 'fact_ventas_anon.csv'}');")
    con.execute(f"CREATE VIEW dim_calendario AS SELECT * FROM read_csv_auto('{DATA_DIR / 'dim_calendario.csv'}');")
    con.execute(f"CREATE VIEW dim_canal AS SELECT * FROM read_csv_auto('{DATA_DIR / 'dim_canal.csv'}');")
    con.execute(f"CREATE VIEW dim_producto AS SELECT * FROM read_csv_auto('{DATA_DIR / 'dim_producto_anon.csv'}');")

    sql_text = SQL_FILE.read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip() and not all(ln.strip().startswith("--") or ln.strip() == "" for ln in s.strip().splitlines())]

    for idx, stmt in enumerate(statements, start=1):
        print(f"\n==================== QUERY {idx} ====================")
        df_res = con.execute(stmt).df()
        print(df_res.to_string(index=False))

    con.close()
    print(f"\nDuckDB SQL validation OK ({len(statements)} queries executed).")


if __name__ == "__main__":
    main()
