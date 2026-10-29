import duckdb, os
con = duckdb.connect(os.environ["HELIO_DUCKDB"], read_only=True)
q = """
SELECT time, dst
FROM main.features_hourly
WHERE time > TIMESTAMP '2022-06-01 00:00:00'
ORDER BY dst
LIMIT 5
"""
print(con.execute(q).df().to_string())
