from __future__ import annotations

import functools
import importlib.util
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytrec_eval

# Required: ``python week18_ranking.py``  ->  ``week18_output/ranking_metrics.csv``,
# ``week18_output/required_tune_sweep.csv`` (every BM25/LM tuning trial).
# Optional (PDF §3): ``python week18_ranking.py --appendix``  ->  ``week18_output/appendix/`` CSVs.
# Env: ``SE_TUNE_METRIC``, ``SE_APPENDIX_MAX_TOPICS``, ``SE_APPENDIX_TUNE_DEPTH``, ``TREC_EVAL``.

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_ROOT = PROJECT if (PROJECT / "train_queries.csv").is_file() else ROOT
WEEK17_INDEX_DIR = PROJECT / "week17" / "indexes"
OUT_DIR = ROOT / "week18_output"
TREC_DIR = OUT_DIR / "trec"
APPENDIX_DIR = OUT_DIR / "appendix"

# Optional (PDF §3): further models/measures/cut-offs; indices without stopword removal.
APPENDIX_MEASURES: frozenset[str] = frozenset(
    {
        "ndcg_cut.1",
        "ndcg_cut.3",
        "ndcg_cut.5",
        "ndcg_cut.10",
        "ndcg_cut.15",
        "ndcg_cut.20",
        "ndcg_cut.30",
        "ndcg_cut.50",
        "map",
        "recip_rank",
        "P.1",
        "P.3",
        "P.5",
        "P.10",
        "P.15",
        "P.20",
        "P.30",
        "recall.1",
        "recall.3",
        "recall.5",
        "recall.10",
        "recall.15",
        "recall.20",
        "recall.30",
        "success.1",
        "bpref",
    }
)


@functools.lru_cache(maxsize=1)
def _week17_indexing_module():
    path = PROJECT / "week17" / "week17_indexing.py"
    spec = importlib.util.spec_from_file_location("_week17_indexing", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def discover_jdk_home() -> Path:
    jdk = _week17_indexing_module().discover_jdk_home()
    if jdk is None:
        raise SystemExit("No JDK found; set JAVA_HOME or install a 64-bit JDK.")
    return jdk


def init_pyterrier() -> None:
    import pyterrier as pt

    jdk = discover_jdk_home()
    pt.java.set_java_home(str(jdk))
    os.environ.setdefault("JAVA_HOME", str(jdk))
    if not pt.java.started():
        pt.java.init()


def load_topics() -> pd.DataFrame:
    df = pd.read_csv(DATA_ROOT / "train_queries.csv")
    df["qid"] = df["qid"].astype(str)
    if "text" not in df.columns:
        raise ValueError("train_queries.csv must have a 'text' column")
    return df.rename(columns={"text": "query"})[["qid", "query"]]


def load_qrels_dict() -> dict[str, dict[str, int]]:
    """pytrec_eval qrels: qid -> {docno: relevance} (max rel if duplicates)."""
    qrels = defaultdict(dict)
    df = pd.read_csv(DATA_ROOT / "train_qrels.csv")
    for row in df.itertuples(index=False):
        qid = str(row.qid)
        doc = str(row.docno)
        rel = int(row.relevance)
        prev = qrels[qid].get(doc)
        qrels[qid][doc] = max(prev, rel) if prev is not None else rel
    return dict(qrels)


def set_termpipelines(pipeline: str) -> None:
    import pyterrier as pt

    pt.terrier.J.ApplicationSetup.setProperty("termpipelines", pipeline)


def open_index(folder_name: str, termpipelines: str):
    import pyterrier as pt

    props = WEEK17_INDEX_DIR / folder_name / "data.properties"
    if not props.is_file():
        raise FileNotFoundError(
            f"Missing index at {props}. Build indices with week17/week17_indexing.py first."
        )
    set_termpipelines(termpipelines)
    # PyTerrier expects the index *folder* (containing data.properties), not the properties file path.
    return pt.terrier.TerrierIndex.coerce(str(props.parent.resolve()))


def retrieval_pipe(index, model: str, **kwargs):
    """Build tokenise >> retriever for ``model`` (TerrierIndex helper names)."""
    import pyterrier as pt

    tok = pt.rewrite.tokenise()
    nr = int(kwargs.get("num_results", 1000))

    if model == "bm25":
        r = index.bm25(
            k1=float(kwargs["k1"]),
            b=float(kwargs["b"]),
            num_results=nr,
        )
    elif model == "dirichlet_lm":
        r = index.dirichlet_lm(mu=float(kwargs["mu"]), num_results=nr)
    elif model == "pl2":
        r = index.pl2(c=float(kwargs["c"]), num_results=nr)
    elif model == "hiemstra_lm":
        r = index.hiemstra_lm(Lambda=float(kwargs["Lambda"]), num_results=nr)
    elif model == "dph":
        r = index.dph(num_results=nr)
    elif model == "tf_idf":
        r = index.tf_idf(
            k1=float(kwargs["k1"]),
            b=float(kwargs["b"]),
            num_results=nr,
        )
    else:
        raise ValueError(f"unknown model: {model}")
    return tok >> r


def results_to_run_dict(res: pd.DataFrame, topics: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Ensure every topic qid appears (empty dict if no hits) so pytrec_eval scores all queries."""
    run: dict[str, dict[str, float]] = {str(q): {} for q in topics["qid"]}
    for row in res.itertuples(index=False):
        qid = str(row.qid)
        doc = str(row.docno)
        run[qid][doc] = float(row.score)
    return run


def mean_metric(qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]], measure: str) -> float:
    """Mean of ``measure`` over queries that appear in ``qrels``."""
    ev = pytrec_eval.RelevanceEvaluator(qrels, {measure})
    per_q = ev.evaluate(run)
    key = measure.replace(".", "_")
    vals = []
    for qid in qrels:
        if qid not in per_q:
            continue
        if key not in per_q[qid]:
            raise KeyError(f"Missing {key} in scores for qid={qid}: {per_q[qid]!r}")
        vals.append(per_q[qid][key])
    return float(np.mean(vals)) if vals else 0.0


def evaluate_means(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    measures: set[str] | frozenset[str],
) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, set(measures))
    per_q = ev.evaluate(run)
    keys = sorted({k for s in per_q.values() for k in s.keys()})
    out: dict[str, float] = {}
    for mk in keys:
        vals = [per_q[q][mk] for q in per_q if mk in per_q[q]]
        if vals:
            out[mk] = float(np.mean(vals))
    return out


def evaluate_all_means(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
) -> dict[str, float]:
    measures = {
        "ndcg_cut.5",
        "ndcg_cut.10",
        "ndcg_cut.20",
        "map",
        "recip_rank",
        "P.5",
        "P.10",
        "P.20",
        "recall.5",
        "recall.10",
        "recall.20",
    }
    return evaluate_means(qrels, run, measures)


def write_trec_qrels(path: Path, qrels: dict[str, dict[str, int]]) -> None:
    lines = []
    for qid, docs in sorted(qrels.items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0]):
        for doc, rel in sorted(docs.items()):
            lines.append(f"{qid} 0 {doc} {rel}\n")
    path.write_text("".join(lines), encoding="utf-8")


def write_trec_run(path: Path, run: dict[str, dict[str, float]], runtag: str) -> None:
    lines = []
    for qid in sorted(run.keys(), key=lambda x: int(x) if x.isdigit() else x):
        ranked = sorted(run[qid].items(), key=lambda kv: (-kv[1], kv[0]))
        for rank, (doc, score) in enumerate(ranked):
            lines.append(f"{qid} Q0 {doc} {rank} {score:.6f} {runtag}\n")
    path.write_text("".join(lines), encoding="utf-8")


def maybe_run_trec_eval_binary(qrels_path: Path, run_path: Path) -> str | None:
    exe = os.environ.get("TREC_EVAL", "").strip() or shutil_which_trec_eval()
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "-c", "-m", "map", "-m", "ndcg_cut.10", "-m", "recip_rank", "-m", "P.10", str(qrels_path), str(run_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return proc.stdout + proc.stderr
    except OSError:
        return None


def shutil_which_trec_eval() -> str | None:
    import shutil

    for name in ("trec_eval", "trec_eval.exe"):
        p = shutil.which(name)
        if p:
            return p
    return None


def tune_grid(
    index,
    model: str,
    topics: pd.DataFrame,
    qrels: dict[str, dict[str, int]],
    configs: list[dict[str, Any]],
    tune_measure: str,
    num_results: int = 50,
    *,
    metrics_for_rows: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Return (best_config, best_mean_score, one dict per tuning trial for CSV logging)."""
    best_cfg = dict(configs[0])
    best_score = -1.0
    sweep_rows: list[dict[str, Any]] = []
    measure_set = (
        metrics_for_rows
        if metrics_for_rows is not None
        else frozenset(
            {
                "ndcg_cut.5",
                "ndcg_cut.10",
                "ndcg_cut.20",
                "map",
                "recip_rank",
                "P.5",
                "P.10",
                "P.20",
                "recall.5",
                "recall.10",
                "recall.20",
            }
        )
    )
    for cfg in configs:
        cfg = dict(cfg)
        pipe = retrieval_pipe(index, model, num_results=num_results, **cfg)
        t0 = time.perf_counter()
        res = pipe.transform(topics)
        elapsed = time.perf_counter() - t0
        run = results_to_run_dict(res, topics)
        score = mean_metric(qrels, run, tune_measure)
        print(f"  tune {model} {cfg} -> {tune_measure}={score:.5f} ({elapsed:.1f}s)")
        metrics = evaluate_means(qrels, run, measure_set)
        row = {
            "phase": "tune",
            "model": model,
            "params_json": json.dumps(cfg),
            "tune_metric_name": tune_measure,
            "tune_metric_value": score,
            "elapsed_s": round(elapsed, 3),
            "mean_retrieval_ms_per_query": round(elapsed / len(topics) * 1000.0, 4),
        }
        row.update({f"mean_{k}": v for k, v in sorted(metrics.items())})
        sweep_rows.append(row)
        if score > best_score:
            best_score = score
            best_cfg = dict(cfg)
    return best_cfg, best_score, sweep_rows


def qrels_for_topics(qrels: dict[str, dict[str, int]], topics: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Restrict qrels to topic qids (for subsampled appendix runs)."""
    want = set(topics["qid"].astype(str))
    return {q: d for q, d in qrels.items() if q in want}


def run_appendix_sweep() -> None:
    """
    PDF §3 [OPTIONAL]: extra models, extra measures/cut-offs, and indices *without*
    stopword removal. Writes ``appendix/optional_param_sweep.csv`` and
    ``appendix/optional_best_by_group.csv``.

    Environment:
      ``SE_APPENDIX_MAX_TOPICS`` — if set to an integer, only the first N training topics
      are used (faster dry runs; default = all topics).
      ``SE_APPENDIX_TUNE_DEPTH`` — max retrieved docs per query during tuning (default 50).
    """
    init_pyterrier()

    tune_measure = os.environ.get("SE_TUNE_METRIC", "ndcg_cut.10").strip()
    tune_depth = int(os.environ.get("SE_APPENDIX_TUNE_DEPTH", "50"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    APPENDIX_DIR.mkdir(parents=True, exist_ok=True)

    topics = load_topics()
    lim = os.environ.get("SE_APPENDIX_MAX_TOPICS", "").strip()
    if lim.isdigit():
        n = int(lim)
        topics = topics.head(n).copy()
        print(f"[appendix] Using first {len(topics)} topics (SE_APPENDIX_MAX_TOPICS={n})")

    qrels = qrels_for_topics(load_qrels_dict(), topics)

    bm25_grid = [{"k1": k1, "b": b} for k1 in (0.6, 1.2, 2.0) for b in (0.3, 0.75)]
    lm_grid = [{"mu": mu} for mu in (500.0, 2000.0, 4000.0, 8000.0)]
    pl2_grid = [{"c": c} for c in (0.75, 2.0, 6.0)]
    hiem_grid = [{"Lambda": L} for L in (0.08, 0.2, 0.35)]
    dph_grid: list[dict[str, Any]] = [{}]
    tfidf_grid = [{"k1": k1, "b": b} for k1 in (0.8, 1.5) for b in (0.4, 0.75)]

    all_rows: list[dict[str, Any]] = []

    # --- A: indices without stopword removal (full + stem only) ---
    no_stop_jobs = [
        ("index_full", "", "no_stop_full"),
        ("index_stemming", "PorterStemmer", "no_stop_stem"),
    ]
    model_grids: list[tuple[str, list[dict[str, Any]]]] = [
        ("bm25", bm25_grid),
        ("dirichlet_lm", lm_grid),
        ("pl2", pl2_grid),
        ("hiemstra_lm", hiem_grid),
        ("dph", dph_grid),
        ("tf_idf", tfidf_grid),
    ]

    for folder, termpipe, tag in no_stop_jobs:
        print(f"\n[appendix A] index={folder} ({termpipe})")
        idx = open_index(folder, termpipe)
        for model, grid in model_grids:
            print(f"  -- tune {model} ({len(grid)} configs) --")
            _best, _sc, rows = tune_grid(
                idx,
                model,
                topics,
                qrels,
                grid,
                tune_measure,
                num_results=tune_depth,
                metrics_for_rows=APPENDIX_MEASURES,
            )
            for r in rows:
                all_rows.append(
                    {
                        "sweep_group": "no_stopword_index",
                        "index": folder,
                        "termpipelines": termpipe,
                        "index_tag": tag,
                        **r,
                    }
                )

    # --- B: stopword indices — additional models only (BM25/LM already in required sweep) ---
    stop_jobs = [
        ("index_stopwords", "Stopwords", "stopwords"),
        ("index_stopwords_stemming", "Stopwords,PorterStemmer", "stopwords_stem"),
    ]
    extra_grids: list[tuple[str, list[dict[str, Any]]]] = [
        ("pl2", pl2_grid),
        ("hiemstra_lm", hiem_grid),
        ("dph", dph_grid),
        ("tf_idf", tfidf_grid),
    ]

    for folder, termpipe, tag in stop_jobs:
        print(f"\n[appendix B] index={folder} ({termpipe}) - extra models")
        idx = open_index(folder, termpipe)
        for model, grid in extra_grids:
            print(f"  -- tune {model} ({len(grid)} configs) --")
            _best, _sc, rows = tune_grid(
                idx,
                model,
                topics,
                qrels,
                grid,
                tune_measure,
                num_results=tune_depth,
                metrics_for_rows=APPENDIX_MEASURES,
            )
            for r in rows:
                all_rows.append(
                    {
                        "sweep_group": "stopword_index_extra_models",
                        "index": folder,
                        "termpipelines": termpipe,
                        "index_tag": tag,
                        **r,
                    }
                )

    sweep_path = APPENDIX_DIR / "optional_param_sweep.csv"
    df = pd.DataFrame(all_rows)
    df.to_csv(sweep_path, index=False)
    print(f"\n[appendix] Wrote {sweep_path} ({len(df)} rows)")

    if not df.empty and "tune_metric_value" in df.columns:
        gb_cols = ["sweep_group", "index", "model"]
        best = df.loc[df.groupby(gb_cols)["tune_metric_value"].idxmax()].reset_index(drop=True)
        best_path = APPENDIX_DIR / "optional_best_by_group.csv"
        best.to_csv(best_path, index=False)
        print(f"[appendix] Wrote {best_path} ({len(best)} best configs)")

    meta = {
        "tune_measure": tune_measure,
        "tune_depth": tune_depth,
        "num_topics": len(topics),
        "measures": sorted(APPENDIX_MEASURES),
        "sweep_csv": str(sweep_path.relative_to(PROJECT)),
    }
    (APPENDIX_DIR / "optional_sweep_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"[appendix] Wrote {APPENDIX_DIR / 'optional_sweep_meta.json'}")


def main() -> None:
    init_pyterrier()

    tune_measure = os.environ.get("SE_TUNE_METRIC", "ndcg_cut.10").strip()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TREC_DIR.mkdir(parents=True, exist_ok=True)

    topics = load_topics()
    qrels = load_qrels_dict()

    write_trec_qrels(TREC_DIR / "train.qrels", qrels)

    # --- tuning grids (compact but reasonable for coursework) ---
    bm25_grid = [{"k1": k1, "b": b} for k1 in (0.6, 1.2, 2.0) for b in (0.3, 0.75)]
    lm_grid = [{"mu": mu} for mu in (500.0, 2000.0, 4000.0, 8000.0)]

    index_jobs = [
        ("index_stopwords", "Stopwords", "stopwords"),
        ("index_stopwords_stemming", "Stopwords,PorterStemmer", "stopwords_stem"),
    ]

    summary_rows: list[dict[str, Any]] = []
    required_sweep_rows: list[dict[str, Any]] = []

    for folder, termpipe, tag in index_jobs:
        print(f"\n=== Index {folder} ({termpipe}) ===")
        idx = open_index(folder, termpipe)

        print("-- Tuning BM25 --")
        best_bm25, bm25_tune_score, rows_b = tune_grid(
            idx, "bm25", topics, qrels, bm25_grid, tune_measure, num_results=50
        )
        for r in rows_b:
            required_sweep_rows.append({"index": folder, "termpipelines": termpipe, "index_tag": tag, **r})
        print(f"Best BM25: {best_bm25} ({tune_measure}={bm25_tune_score:.5f})")

        print("-- Tuning DirichletLM --")
        best_lm, lm_tune_score, rows_l = tune_grid(
            idx, "dirichlet_lm", topics, qrels, lm_grid, tune_measure, num_results=50
        )
        for r in rows_l:
            required_sweep_rows.append({"index": folder, "termpipelines": termpipe, "index_tag": tag, **r})
        print(f"Best DirichletLM: {best_lm} ({tune_measure}={lm_tune_score:.5f})")

        for model_name, best_cfg, model_key in (
            ("BM25", best_bm25, "bm25"),
            ("DirichletLM", best_lm, "dirichlet_lm"),
        ):
            pipe = retrieval_pipe(idx, model_key, num_results=1000, **best_cfg)
            t0 = time.perf_counter()
            res = pipe.transform(topics)
            retr_s = time.perf_counter() - t0
            mean_retr_ms = round(retr_s / len(topics) * 1000.0, 3)

            run_dict = results_to_run_dict(res, topics)
            run_path = TREC_DIR / f"run_{tag}_{model_key}.txt"
            write_trec_run(run_path, run_dict, runtag=f"se2026_{tag}_{model_key}")

            metrics = evaluate_all_means(qrels, run_dict)
            row = {
                "index": folder,
                "model": model_name,
                "tune_metric": tune_measure,
                "best_params_json": json.dumps(best_cfg),
                "mean_retrieval_ms_per_query": mean_retr_ms,
                **{f"mean_{k}": v for k, v in sorted(metrics.items())},
            }
            summary_rows.append(row)

            print(f"\n{model_name} final metrics (mean over topics):")
            for k, v in sorted(metrics.items()):
                print(f"  {k}: {v:.5f}")
            print(f"  mean_retrieval_ms_per_query: {mean_retr_ms}")

            txt = maybe_run_trec_eval_binary(TREC_DIR / "train.qrels", run_path)
            if txt:
                print(f"\n--- trec_eval snippet ({run_path.name}) ---\n{txt[:2000]}")

    out_csv = OUT_DIR / "ranking_metrics.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv}")

    sweep_csv = OUT_DIR / "required_tune_sweep.csv"
    pd.DataFrame(required_sweep_rows).to_csv(sweep_csv, index=False)
    print(f"Wrote {sweep_csv} (all required BM25 / Dirichlet tuning trials for appendix)")
    print(f"TREC qrels/runs under {TREC_DIR}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Week 18–19 ranking (required) and optional §3 appendix sweep.",
    )
    p.add_argument(
        "--appendix",
        action="store_true",
        help="Run optional models/measures and non–stopword indices; writes week18_output/appendix/*.csv",
    )
    args = p.parse_args()
    if args.appendix:
        run_appendix_sweep()
    else:
        main()
