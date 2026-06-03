#!/usr/bin/env python3
"""Fill avg_query_time_ms in index_statistics.csv for existing indices."""
from __future__ import annotations

import pandas as pd

from week17_indexing import (
    INDEX_BASE,
    INDEX_SPECS,
    OUT_DIR,
    QUERIES_PATH,
    measure_avg_query_search_ms,
    query_timing_frame,
)


def main() -> None:
    import pyterrier as pt
    from week17_indexing import discover_jdk_home, termpipelines_to_indexer_kwargs

    jdk = discover_jdk_home()
    if jdk is None:
        raise SystemExit("No JDK found")
    pt.java.set_java_home(str(jdk))
    if not pt.java.started():
        pt.java.init()

    query_df = pd.read_csv(QUERIES_PATH)
    timing_df = query_timing_frame(query_df)
    print(f"Timing {len(timing_df)} queries per index.")

    csv_path = OUT_DIR / "index_statistics.csv"
    table = pd.read_csv(csv_path)

    for name, termpipes in INDEX_SPECS:
        print(f"Timing {name} ...")
        index_ref = str(INDEX_BASE / name)
        avg_ms = measure_avg_query_search_ms(timing_df, index_ref, termpipes)
        table.loc[table["index_name"] == name, "avg_query_time_ms"] = avg_ms
        print(f"  {name}: {avg_ms} ms")

    table.to_csv(csv_path, index=False)
    print(table.to_string(index=False))
    print("Wrote", csv_path)


if __name__ == "__main__":
    main()
