"""The five most negative Dst hours in the warehouse after a given date.

Usage: set HELIO_DUCKDB to the warehouse file, then
    python worststorm.py              (after 2022-06-01, the start of the test period)
    python worststorm.py 2020-01-01

Run it as a script rather than pasting the SQL into a shell: an unquoted `>` in
`time > '2022-06-01'` makes the shell redirect output into a file named
2022-06-01.
"""
import os
import sys

import duckdb

db = os.environ.get("HELIO_DUCKDB")
if not db:
    raise SystemExit("Set HELIO_DUCKDB first.")
after = sys.argv[1] if len(sys.argv) > 1 else "2022-06-01"

con = duckdb.connect(db, read_only=True)
q = """
SELECT time, dst
FROM main.features_hourly
WHERE time > CAST(? AS TIMESTAMP)
ORDER BY dst
LIMIT 5
"""
print(con.execute(q, [after]).df().to_string())
