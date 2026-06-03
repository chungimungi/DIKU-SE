from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from time import time_ns
from typing import Iterator

import pandas as pd


def _resolve_data_root(script_dir: Path) -> Path:
    """Use script folder if data lives there, else parent (e.g. week17/ vs SE/)."""
    if (script_dir / "docs2.jsonl").is_file():
        return script_dir
    if (script_dir.parent / "docs2.jsonl").is_file():
        return script_dir.parent
    return script_dir


ROOT = Path(__file__).resolve().parent
DATA_ROOT = _resolve_data_root(ROOT)
DOCS_PATH = DATA_ROOT / "docs2.jsonl"
QUERIES_PATH = DATA_ROOT / "train_queries.csv"
INDEX_BASE = ROOT / "indexes"
OUT_DIR = ROOT / "week17_output"


def discover_jdk_home() -> Path | None:
    """
    Return a JDK root when JAVA_HOME is missing or invalid.

    64-bit Python requires a 64-bit JDK (typically under ``Program Files``).
    We require ``javac`` and a usable ``jvm.dll`` so JRE-only installs are skipped.
    """
    java_exe = "java.exe" if os.name == "nt" else "java"

    def has_jvm_dll(path: Path) -> bool:
        if os.name != "nt":
            return True
        return (path / "bin" / "server" / "jvm.dll").is_file() or (
            path / "bin" / "client" / "jvm.dll"
        ).is_file()

    def is_jdk(path: Path) -> bool:
        if not path.is_dir():
            return False
        if not (path / "bin" / java_exe).is_file():
            return False
        if not has_jvm_dll(path):
            return False
        javac = path / "bin" / ("javac.exe" if os.name == "nt" else "javac")
        return javac.is_file()

    env = os.environ.get("JAVA_HOME", "").strip()
    if env:
        p = Path(env)
        if is_jdk(p):
            return p.resolve()

    candidates: list[Path] = []
    if os.name == "nt":
        bases = [os.environ.get("ProgramFiles", r"C:\Program Files")]
        if sys.maxsize <= 2**32:
            bases.append(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        for base in bases:
            java_root = Path(base) / "Java"
            if java_root.is_dir():
                for child in java_root.iterdir():
                    if child.is_dir() and is_jdk(child):
                        candidates.append(child.resolve())
            for vendor in ("Eclipse Adoptium", "Microsoft", "Amazon Corretto"):
                vd = Path(base) / vendor
                if not vd.is_dir():
                    continue
                for child in vd.iterdir():
                    if child.is_dir() and is_jdk(child):
                        candidates.append(child.resolve())
    else:
        for root in (Path("/usr/lib/jvm"), Path("/Library/Java/JavaVirtualMachines")):
            if not root.is_dir():
                continue
            for child in root.iterdir():
                if child.is_dir():
                    if child.suffix == ".jdk" and sys.platform == "darwin":
                        home = child / "Contents" / "Home"
                        if is_jdk(home):
                            candidates.append(home.resolve())
                    elif is_jdk(child):
                        candidates.append(child.resolve())

    if not candidates:
        return None

    candidates.sort(key=lambda p: p.name, reverse=True)
    return candidates[0]

INDEX_SPECS: list[tuple[str, str]] = [
    ("index_full", ""),
    ("index_stopwords", "Stopwords"),
    ("index_stemming", "PorterStemmer"),
    ("index_stopwords_stemming", "Stopwords,PorterStemmer"),
]


def termpipelines_to_indexer_kwargs(termpipelines: str) -> tuple[object, object]:
    """Map Terrier termpipeline names to PyTerrier 1.x indexer stopwords/stemmer args."""
    from pyterrier.terrier.stemmer import TerrierStemmer
    from pyterrier.terrier.stopwords import TerrierStopwords

    parts = {p.strip() for p in termpipelines.split(",") if p.strip()}
    stopwords = TerrierStopwords.terrier if "Stopwords" in parts else TerrierStopwords.none
    stemmer = TerrierStemmer.porter if "PorterStemmer" in parts else TerrierStemmer.none
    return stopwords, stemmer


def iter_documents(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield {"docno": str(obj["docno"]), "text": obj["text"]}


def directory_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def index_ref_to_fs_root(index_ref: object) -> Path:
    """Resolve PyTerrier index location (path string or Java IndexRef) to a directory for disk sizing."""
    if isinstance(index_ref, (str, Path)):
        p = Path(os.path.expandvars(os.path.expanduser(str(index_ref))))
    else:
        p = Path(str(index_ref.toString()))
    if p.is_file():
        return p.parent
    return p


def query_timing_frame(query_df: pd.DataFrame) -> pd.DataFrame:
    """Subset training queries for Week 17 timing (default: all 10,000)."""
    limit = os.environ.get("SE_WEEK17_QUERY_TIMING_N", "").strip()
    if limit.isdigit() and int(limit) > 0:
        return query_df.head(int(limit)).copy()
    return query_df


def measure_avg_query_search_ms(
    query_df: pd.DataFrame,
    index_ref: object,
    termpipelines: str,
) -> float:
    """
    Mean wall-clock ms per training query: TerrierQL parse, matching terms,
    term pipeline, and inverted-list traversal for each matched query term.
    Query preprocessing matches indexed term processing via ``termpipelines``.
    """
    import pyterrier as pt

    tok = pt.rewrite.tokenise()
    qdf = query_df.rename(columns={"text": "query"})
    qdf = tok(qdf)

    index = pt.IndexFactory.of(index_ref)
    pt.terrier.J.ApplicationSetup.setProperty("termpipelines", termpipelines)

    lex = index.getLexicon()
    inv = index.getInvertedIndex()
    total_ns = 0
    n = len(qdf)
    if n == 0:
        return 0.0

    for row in pt.tqdm(qdf.itertuples(index=False), total=n):
        start = time_ns()
        rq = pt.terrier.J.Request()
        rq.setQueryID(str(row.qid))
        rq.setOriginalQuery(row.query)
        rq.setIndex(index)
        pt.terrier.J.TerrierQLParser().process(None, rq)
        pt.terrier.J.TerrierQLToMatchingQueryTerms().process(None, rq)
        pt.terrier.J.ApplyTermPipeline().process(None, rq)
        for term in rq.getMatchingQueryTerms():
            term_str = term.getKey().toString()
            le = lex.getLexiconEntry(term_str)
            if le is None:
                continue
            for posting in inv.getPostings(le):
                posting.getId()
        total_ns += time_ns() - start

    return round(total_ns / 1_000_000 / n, 2)


def build_index(name: str, termpipelines: str) -> tuple[object, float]:
    """Returns (index_ref from Terrier — path string or Java IndexRef, build time seconds)."""
    import pyterrier as pt

    out_dir = INDEX_BASE / name
    out_dir.mkdir(parents=True, exist_ok=True)

    stopwords, stemmer = termpipelines_to_indexer_kwargs(termpipelines)

    # PyTerrier 1.x applies stopwords/stemmer via constructor kwargs; ApplicationSetup alone
    # is ignored and defaults to Stopwords+PorterStemmer for every index.
    indexer = pt.IterDictIndexer(
        str(out_dir),
        meta={"docno": 40},
        text_attrs=["text"],
        overwrite=True,
        stopwords=stopwords,
        stemmer=stemmer,
    )
    t0 = time.perf_counter()
    index_ref = indexer.index(iter_documents(DOCS_PATH))
    elapsed = time.perf_counter() - t0
    return index_ref, elapsed


def row_for_index(
    name: str,
    termpipelines: str,
    index_ref: object,
    build_s: float,
    query_df: pd.DataFrame,
) -> dict:
    import pyterrier as pt

    index = pt.IndexFactory.of(index_ref)
    stats = index.getCollectionStatistics()
    n_docs = stats.getNumberOfDocuments()
    n_terms = stats.getNumberOfUniqueTerms()
    n_tokens = stats.getNumberOfTokens()
    idx_root = index_ref_to_fs_root(index_ref)
    size_b = directory_size_bytes(idx_root)

    skip_timing = os.environ.get("SE_WEEK17_SKIP_QUERY_TIMING", "").strip() == "1"
    if skip_timing:
        avg_ms = float("nan")
    else:
        timing_df = query_timing_frame(query_df)
        avg_ms = measure_avg_query_search_ms(timing_df, index_ref, termpipelines)

    return {
        "index_name": name,
        "termpipelines": termpipelines or "(none)",
        "num_documents": int(n_docs),
        "num_unique_terms": int(n_terms),
        "num_tokens": int(n_tokens),
        "index_size_bytes": size_b,
        "index_size_mb": round(size_b / (1024 * 1024), 2),
        "index_build_time_s": round(build_s, 2),
        "avg_query_time_ms": avg_ms,
    }


def main() -> None:
    import pyterrier as pt

    jdk = discover_jdk_home()
    if jdk is None:
        raise SystemExit(
            "Could not find a JDK. Install one (e.g. Eclipse Temurin) or set JAVA_HOME "
            "to the JDK directory (the folder that contains bin/java.exe)."
        )
    pt.java.set_java_home(str(jdk))
    os.environ.setdefault("JAVA_HOME", str(jdk))

    if not pt.java.started():
        pt.java.init()

    INDEX_BASE.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    query_df = pd.read_csv(QUERIES_PATH)
    timing_n = len(query_timing_frame(query_df))
    if os.environ.get("SE_WEEK17_SKIP_QUERY_TIMING", "").strip() == "1":
        print("Skipping query timing (SE_WEEK17_SKIP_QUERY_TIMING=1).")
    else:
        print(f"Query timing uses {timing_n} training queries.")

    rows: list[dict] = []
    for name, termpipes in INDEX_SPECS:
        print(f"Building {name} (termpipelines={termpipes!r}) ...")
        index_ref, build_s = build_index(name, termpipes)
        print(f"  index_ref={index_ref!r}, build_time={build_s:.2f}s")
        rows.append(row_for_index(name, termpipes, index_ref, build_s, query_df))

    table = pd.DataFrame(rows)
    out_csv = OUT_DIR / "index_statistics.csv"
    table.to_csv(out_csv, index=False)
    print()
    print(table.to_string(index=False))
    print()
    print("Wrote", out_csv)


if __name__ == "__main__":
    main()
