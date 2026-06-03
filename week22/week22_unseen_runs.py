from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
W18_PATH = PROJECT / "week18" / "week18_ranking.py"
W20_PATH = PROJECT / "week20" / "week20_query_expansion.py"
OUT_DIR = ROOT / "week22_output"
RUN_DIR = OUT_DIR / "runs"
ZIP_PATH = OUT_DIR / "unseen_runs.zip"
RUN_TAG_RE = re.compile(r"^[a-z]{3}[0-9]{3}[A-Z]{3}[0-9]{3}$")


@dataclass(frozen=True)
class RunConfig:
    tag: str
    description: str
    index: str
    termpipeline: str
    model_key: str
    params: dict[str, float]
    feedback: str = "none"
    fb_terms: int | None = None
    fb_docs: int | None = None
    fb_lambda: float | None = None


DEFAULT_RUNS: tuple[RunConfig, ...] = (
    RunConfig(
        tag="aru021BAS001",
        description="Best seen baseline: BM25, stopword removal and Porter stemming.",
        index="index_stopwords_stemming",
        termpipeline="Stopwords,PorterStemmer",
        model_key="bm25",
        params={"k1": 0.6, "b": 0.75},
    ),
    RunConfig(
        tag="aru022BAS002",
        description="Non-stemmed BM25 baseline to isolate the index pipeline effect.",
        index="index_stopwords",
        termpipeline="Stopwords",
        model_key="bm25",
        params={"k1": 0.6, "b": 0.75},
    ),
    RunConfig(
        tag="aru023LMU003",
        description="Dirichlet language model baseline, stopword removal and Porter stemming.",
        index="index_stopwords_stemming",
        termpipeline="Stopwords,PorterStemmer",
        model_key="dirichlet_lm",
        params={"mu": 500.0},
    ),
    RunConfig(
        tag="aru024RMF004",
        description="Best Week 20 RM3 run on seen NDCG@10: BM25 + RM3.",
        index="index_stopwords_stemming",
        termpipeline="Stopwords,PorterStemmer",
        model_key="bm25",
        params={"k1": 0.6, "b": 0.75},
        feedback="rm3",
        fb_terms=15,
        fb_docs=10,
        fb_lambda=0.65,
    ),
    RunConfig(
        tag="aru025RMC005",
        description="High-recall RM3 variant from the Week 20 sweep: BM25 + more expansion terms.",
        index="index_stopwords_stemming",
        termpipeline="Stopwords,PorterStemmer",
        model_key="bm25",
        params={"k1": 0.6, "b": 0.75},
        feedback="rm3",
        fb_terms=25,
        fb_docs=10,
        fb_lambda=0.65,
    ),
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_test_topics(path: Path) -> pd.DataFrame:
    import pandas as pd

    df = pd.read_csv(path)
    if "qid" not in df.columns or "text" not in df.columns:
        raise ValueError(f"{path} must have qid,text columns")
    return df.rename(columns={"text": "query"}).assign(qid=lambda x: x["qid"].astype(str))[["qid", "query"]]


def make_pipeline(w18, w20, cfg: RunConfig, *, k_final: int):
    idx = w18.open_index(cfg.index, cfg.termpipeline)
    if cfg.feedback == "none":
        return w20.make_baseline_pipe(idx, cfg.model_key, cfg.params, k_final)
    if cfg.feedback == "rm3":
        if cfg.fb_terms is None or cfg.fb_docs is None or cfg.fb_lambda is None:
            raise ValueError(f"RM3 config {cfg.tag} is missing feedback parameters")
        return w20.make_rm3_pipeline(
            idx,
            cfg.model_key,
            cfg.params,
            fb_terms=cfg.fb_terms,
            fb_docs=cfg.fb_docs,
            fb_lambda=cfg.fb_lambda,
            k_first=50,
            k_final=k_final,
        )
    raise ValueError(f"Unsupported feedback={cfg.feedback!r} for {cfg.tag}")


def write_trec_run(path: Path, results: pd.DataFrame, topics: pd.DataFrame, tag: str, *, max_docs: int) -> None:
    topic_ids = list(topics["qid"].astype(str))
    grouped = {str(qid): group.copy() for qid, group in results.groupby("qid", sort=False)}
    lines: list[str] = []
    for qid in topic_ids:
        group = grouped.get(qid)
        if group is None or group.empty:
            continue
        if "rank" in group.columns:
            group = group.sort_values(["rank", "score", "docno"], ascending=[True, False, True])
        else:
            group = group.sort_values(["score", "docno"], ascending=[False, True])
        for rank, row in enumerate(group.head(max_docs).itertuples(index=False), start=1):
            lines.append(f"{qid} Q0 {row.docno} {rank} {float(row.score):.10f} {tag}\n")
    path.write_text("".join(lines), encoding="utf-8")


def validate_run_file(path: Path, tag: str, topic_ids: set[str], *, max_docs: int) -> dict[str, Any]:
    if not RUN_TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid run tag {tag!r}; expected [a-z]{{3}}[0-9]{{3}}[A-Z]{{3}}[0-9]{{3}}")
    counts = {qid: 0 for qid in topic_ids}
    last_score: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"{path.name}:{line_no}: expected 6 whitespace-separated fields")
            qid, q0, docno, rank_s, score_s, row_tag = parts
            if qid not in topic_ids:
                raise ValueError(f"{path.name}:{line_no}: unknown qid {qid}")
            if q0 != "Q0":
                raise ValueError(f"{path.name}:{line_no}: second field must be Q0")
            if row_tag != tag:
                raise ValueError(f"{path.name}:{line_no}: tag {row_tag!r} does not match filename tag {tag!r}")
            rank = int(rank_s)
            score = float(score_s)
            counts[qid] += 1
            if rank != counts[qid]:
                raise ValueError(f"{path.name}:{line_no}: expected rank {counts[qid]}, got {rank}")
            if counts[qid] > max_docs:
                raise ValueError(f"{path.name}:{line_no}: more than {max_docs} docs for qid {qid}")
            if qid in last_score and score > last_score[qid]:
                raise ValueError(f"{path.name}:{line_no}: scores are not non-increasing for qid {qid}")
            last_score[qid] = score
            pair = (qid, docno)
            if pair in seen_pairs:
                raise ValueError(f"{path.name}:{line_no}: duplicate docno {docno} for qid {qid}")
            seen_pairs.add(pair)
    missing = sorted(qid for qid, count in counts.items() if count == 0)
    if missing:
        raise ValueError(f"{path.name}: missing results for {len(missing)} queries, first missing qid={missing[0]}")
    return {
        "file": path.name,
        "tag": tag,
        "queries": len(counts),
        "lines": sum(counts.values()),
        "min_docs_per_query": min(counts.values()),
        "max_docs_per_query": max(counts.values()),
    }


def generate_runs(selected: tuple[RunConfig, ...], *, max_docs: int, dry_run: bool) -> None:
    if not 3 <= len(selected) <= 5:
        raise ValueError("The assignment requires no fewer than 3 and no more than 5 runs.")
    tags = [cfg.tag for cfg in selected]
    if len(tags) != len(set(tags)):
        raise ValueError("Each run must have a different tag.")

    topics = load_test_topics(PROJECT / "test_queries.csv")
    if dry_run:
        print(f"Would generate {len(selected)} runs for {len(topics)} unseen queries:")
        for cfg in selected:
            print(f"  {cfg.tag}: {cfg.description}")
        return

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    w18 = _load_module(W18_PATH, "week18_ranking")
    w20 = _load_module(W20_PATH, "week20_query_expansion")
    w18.init_pyterrier()

    manifest: list[dict[str, Any]] = []
    for cfg in selected:
        out_path = RUN_DIR / f"{cfg.tag}.txt"
        print(f"Generating {out_path.name}: {cfg.description}")
        t0 = time.perf_counter()
        pipe = make_pipeline(w18, w20, cfg, k_final=max_docs)
        results = pipe.transform(topics)
        write_trec_run(out_path, results, topics, cfg.tag, max_docs=max_docs)
        validation = validate_run_file(out_path, cfg.tag, set(topics["qid"]), max_docs=max_docs)
        validation.update(
            {
                "description": cfg.description,
                "index": cfg.index,
                "termpipeline": cfg.termpipeline,
                "model_key": cfg.model_key,
                "params": cfg.params,
                "feedback": cfg.feedback,
                "fb_terms": cfg.fb_terms,
                "fb_docs": cfg.fb_docs,
                "fb_lambda": cfg.fb_lambda,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )
        manifest.append(validation)

    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for row in manifest:
            zf.write(RUN_DIR / row["file"], arcname=row["file"])

    (OUT_DIR / "unseen_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {ZIP_PATH}")
    print(f"Wrote {OUT_DIR / 'unseen_run_manifest.json'}")


def validate_existing() -> None:
    import pandas as pd

    topics = load_test_topics(PROJECT / "test_queries.csv")
    topic_ids = set(topics["qid"])
    rows = []
    for path in sorted(RUN_DIR.glob("*.txt")):
        rows.append(validate_run_file(path, path.stem, topic_ids, max_docs=1000))
    if not 3 <= len(rows) <= 5:
        raise ValueError(f"Expected 3 to 5 run files in {RUN_DIR}, found {len(rows)}")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and validate Week 22 unseen-query TREC runs.")
    parser.add_argument("--max-docs", type=int, default=1000, help="Maximum documents per query; assignment cap is 1000.")
    parser.add_argument("--num-runs", type=int, default=5, choices=[3, 4, 5], help="Generate the first N default runs.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected runs without doing retrieval.")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing run files without retrieval.")
    args = parser.parse_args()

    if args.max_docs > 1000:
        raise ValueError("The assignment allows at most the top 1,000 documents per query.")
    if args.validate_only:
        validate_existing()
        return
    selected = DEFAULT_RUNS[: args.num_runs]
    if args.dry_run:
        topic_count = max(sum(1 for _ in (PROJECT / "test_queries.csv").open(encoding="utf-8")) - 1, 0)
        print(f"Would generate {len(selected)} runs for {topic_count} unseen queries:")
        for cfg in selected:
            print(f"  {cfg.tag}: {cfg.description}")
        return
    generate_runs(selected, max_docs=args.max_docs, dry_run=False)


if __name__ == "__main__":
    main()
