from __future__ import annotations


def _guard_broken_torchvision() -> None:
    """Avoid transformers importing a mismatched torchvision (torch 2.12 vs old tv)."""
    try:
        import transformers.utils as tu

        tu.is_torchvision_available = lambda: False  # noqa: ARG005
        import transformers.utils.import_utils as iu

        iu.is_torchvision_available = lambda: False  # noqa: ARG005
    except ImportError:
        pass


_guard_broken_torchvision()

import argparse
import importlib.util
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytrec_eval
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_ROOT = PROJECT if (PROJECT / "train_queries.csv").is_file() else ROOT
DOCS_PATH = DATA_ROOT / "docs2.jsonl"
W18_PATH = PROJECT / "week18" / "week18_ranking.py"
METRICS_CSV = PROJECT / "week18" / "week18_output" / "ranking_metrics.csv"
OUT_DIR = ROOT / "week23_output"

DEFAULT_RERANKER = "cross-encoder/ettin-reranker-17m-v1"
# jina-reranker-v3 listwise reranks up to 64 docs per query in one forward pass.
JINA_LISTWISE_MAX_DOCS = 64

# Best tuned configs on index_stopwords_stemming (Week 18, NDCG@10).
BACKBONE_INDEX = "index_stopwords_stemming"
BACKBONE_TERMPIPELINE = "Stopwords,PorterStemmer"
BACKBONE_MODELS: dict[str, dict[str, Any]] = {
    "bm25": {"k1": 0.6, "b": 0.75},
    "dirichlet_lm": {"mu": 500.0},
}

W23_MEASURES = frozenset(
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


@dataclass(frozen=True)
class BackboneJob:
    model_key: str
    model_label: str
    params: dict[str, float]


BACKBONE_JOBS: tuple[BackboneJob, ...] = (
    BackboneJob("bm25", "BM25", BACKBONE_MODELS["bm25"]),
    BackboneJob("dirichlet_lm", "DirichletLM", BACKBONE_MODELS["dirichlet_lm"]),
)


def _load_week18():
    spec = importlib.util.spec_from_file_location("week18_ranking", W18_PATH)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_doc_store(path: Path) -> dict[str, str]:
    store: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            store[str(obj["docno"])] = str(obj.get("text", ""))
    return store


def results_to_run_dict(res: pd.DataFrame, topics: pd.DataFrame) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {str(q): {} for q in topics["qid"]}
    for row in res.itertuples(index=False):
        run[str(row.qid)][str(row.docno)] = float(row.score)
    return run


def evaluate_means(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, set(W23_MEASURES))
    per_q = ev.evaluate(run)
    out: dict[str, float] = {}
    for mk in sorted({k for s in per_q.values() for k in s.keys()}):
        vals = [per_q[q][mk] for q in per_q if mk in per_q[q]]
        if vals:
            out[mk] = float(np.mean(vals))
    return out


def per_query_metrics(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    measure: str = "recip_rank",
) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {measure})
    per_q = ev.evaluate(run)
    key = measure.replace(".", "_")
    return {qid: float(scores[key]) for qid, scores in per_q.items() if key in scores}


class JinaRerankerBackend:
    """Listwise reranker via ``jinaai/jina-reranker-v3`` (``trust_remote_code``)."""

    def __init__(self, model, *, max_listwise: int = JINA_LISTWISE_MAX_DOCS) -> None:
        self.model = model
        self.max_listwise = max_listwise

    def score_query(self, query: str, docnos: list[str], texts: list[str]) -> dict[str, float]:
        if not docnos:
            return {}
        scores: dict[str, float] = {}
        listwise_n = min(len(docnos), self.max_listwise)
        if listwise_n > 0:
            results = self.model.rerank(query, texts[:listwise_n])
            for item in results:
                idx = int(item["index"])
                scores[docnos[idx]] = float(item["relevance_score"])
        if len(docnos) > listwise_n:
            min_score = min(scores.values()) if scores else 0.0
            for i, docno in enumerate(docnos[listwise_n:], start=1):
                scores[docno] = min_score - 1e-6 * i
        return scores


class CrossEncoderBackend:
    """Pairwise fallback for CrossEncoder-compatible models (e.g. Qwen3-Reranker)."""

    def __init__(self, model, *, batch_size: int) -> None:
        self.model = model
        self.batch_size = batch_size

    def score_query(self, query: str, docnos: list[str], texts: list[str]) -> dict[str, float]:
        if not docnos:
            return {}
        pairs = list(zip([query] * len(docnos), texts))
        raw = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return {docno: float(s) for docno, s in zip(docnos, raw)}


def rerank_run(
    first_stage: dict[str, dict[str, float]],
    topics: pd.DataFrame,
    doc_store: dict[str, str],
    backend: JinaRerankerBackend | CrossEncoderBackend,
    *,
    k_rerank: int,
) -> dict[str, dict[str, float]]:
    """Rerank the top ``k_rerank`` docs per query; keep tail in first-stage order."""
    out: dict[str, dict[str, float]] = {str(q): {} for q in topics["qid"]}

    for row in tqdm(topics.itertuples(index=False), desc=f"rerank K={k_rerank}", total=len(topics)):
        qid = str(row.qid)
        query = str(row.query)
        ranked = sorted(first_stage.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))
        if not ranked:
            continue
        head = ranked[:k_rerank]
        tail = ranked[k_rerank:]
        docnos = [doc for doc, _ in head]
        texts = [doc_store.get(d, "") for d in docnos]
        scores_map = backend.score_query(query, docnos, texts)
        head_scored = sorted(
            ((doc, scores_map[doc]) for doc in docnos),
            key=lambda kv: (-kv[1], kv[0]),
        )
        merged: list[tuple[str, float]] = list(head_scored)
        if tail:
            min_head = min(s for _, s in merged) if merged else 0.0
            step = 1e-6
            for i, (doc, _orig) in enumerate(tail):
                merged.append((doc, min_head - step * (i + 1)))
        out[qid] = {doc: score for doc, score in merged}
    return out


def load_reranker(model_name: str, device: str | None, *, batch_size: int):
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if "jina-reranker" in model_name.lower():
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            model_name,
            dtype="auto",
            trust_remote_code=True,
        )
        model.eval()
        if device == "cuda":
            model = model.cuda()
        return JinaRerankerBackend(model), device

    _guard_broken_torchvision()
    from sentence_transformers import CrossEncoder

    model_kwargs: dict[str, Any] = {}
    if device == "cuda":
        # ettin-reranker was trained in bf16; float16 is widely supported on GPU.
        model_kwargs["dtype"] = torch.float16
    if "ettin-reranker" in model_name.lower():
        model_kwargs.setdefault("attn_implementation", "sdpa")

    model = CrossEncoder(model_name, device=device, model_kwargs=model_kwargs or None)
    return CrossEncoderBackend(model, batch_size=batch_size), device


def run_experiment(
    *,
    k_retrieve: int,
    k_rerank_values: list[int],
    max_topics: int | None,
    batch_size: int,
    reranker_name: str,
    device: str | None,
    skip_rerank: bool,
) -> None:
    w18 = _load_week18()
    w18.init_pyterrier()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    topics = w18.load_topics()
    if max_topics is not None:
        topics = topics.head(max_topics).copy()
    qrels = w18.load_qrels_dict()

    print(f"Loading documents from {DOCS_PATH} ...")
    doc_store = load_doc_store(DOCS_PATH)
    print(f"Loaded {len(doc_store):,} documents.")

    backend = None
    resolved_device = device
    if not skip_rerank:
        print(f"Loading reranker {reranker_name} ...")
        backend, resolved_device = load_reranker(reranker_name, device, batch_size=batch_size)
        print(f"Reranker on device: {resolved_device}")

    idx = w18.open_index(BACKBONE_INDEX, BACKBONE_TERMPIPELINE)
    summary_rows: list[dict[str, Any]] = []
    delta_frames: list[pd.DataFrame] = []

    for job in BACKBONE_JOBS:
        print(f"\n=== First stage: {job.model_label} (top {k_retrieve}) ===")
        pipe = w18.retrieval_pipe(idx, job.model_key, num_results=k_retrieve, **job.params)
        t0 = time.perf_counter()
        res = pipe.transform(topics)
        first_stage_s = time.perf_counter() - t0
        first_run = results_to_run_dict(res, topics)
        first_ms = first_stage_s / len(topics) * 1000.0

        before_metrics = evaluate_means(qrels, first_run)
        summary_rows.append(
            {
                "stage": "before_rerank",
                "backbone_model": job.model_label,
                "model_key": job.model_key,
                "index": BACKBONE_INDEX,
                "k_retrieve": k_retrieve,
                "k_rerank": k_retrieve,
                "reranker": None,
                "mean_first_stage_ms_per_query": round(first_ms, 4),
                "mean_rerank_ms_per_query": 0.0,
                **{f"mean_{k}": v for k, v in sorted(before_metrics.items())},
            }
        )

        if skip_rerank:
            continue

        before_mrr = per_query_metrics(qrels, first_run, "recip_rank")

        for k_rerank in k_rerank_values:
            if k_rerank > k_retrieve:
                print(f"  Skipping k_rerank={k_rerank} (> k_retrieve={k_retrieve})")
                continue
            print(f"\n--- Reranking top {k_rerank} with {reranker_name} ---")
            t1 = time.perf_counter()
            reranked = rerank_run(
                first_run,
                topics,
                doc_store,
                backend,
                k_rerank=k_rerank,
            )
            rerank_s = time.perf_counter() - t1
            rerank_ms = rerank_s / len(topics) * 1000.0

            after_metrics = evaluate_means(qrels, reranked)
            summary_rows.append(
                {
                    "stage": "after_rerank",
                    "backbone_model": job.model_label,
                    "model_key": job.model_key,
                    "index": BACKBONE_INDEX,
                    "k_retrieve": k_retrieve,
                    "k_rerank": k_rerank,
                    "reranker": reranker_name,
                    "mean_first_stage_ms_per_query": round(first_ms, 4),
                    "mean_rerank_ms_per_query": round(rerank_ms, 4),
                    **{f"mean_{k}": v for k, v in sorted(after_metrics.items())},
                }
            )

            after_mrr = per_query_metrics(qrels, reranked, "recip_rank")
            qid_to_query = dict(zip(topics["qid"].astype(str), topics["query"].astype(str)))
            deltas = []
            for qid in topics["qid"].astype(str):
                b = before_mrr.get(qid, 0.0)
                a = after_mrr.get(qid, 0.0)
                deltas.append(
                    {
                        "qid": qid,
                        "query": qid_to_query.get(qid, ""),
                        "backbone_model": job.model_label,
                        "k_rerank": k_rerank,
                        "mrr_before": b,
                        "mrr_after": a,
                        "mrr_delta": a - b,
                    }
                )
            delta_frames.append(pd.DataFrame(deltas))

    metrics_path = OUT_DIR / "reranking_metrics.csv"
    pd.DataFrame(summary_rows).to_csv(metrics_path, index=False)
    print(f"\nWrote {metrics_path}")

    if delta_frames:
        delta_df = pd.concat(delta_frames, ignore_index=True)
        delta_path = OUT_DIR / "per_query_mrr_delta.csv"
        delta_df.to_csv(delta_path, index=False)
        print(f"Wrote {delta_path}")

        highlight_rows: list[dict[str, Any]] = []
        for (model, k_rerank), group in delta_df.groupby(["backbone_model", "k_rerank"]):
            top = group.nlargest(5, "mrr_delta")
            bottom = group.nsmallest(5, "mrr_delta")
            for label, part in (("most_benefit", top), ("most_hurt", bottom)):
                for row in part.itertuples(index=False):
                    highlight_rows.append(
                        {
                            "category": label,
                            "backbone_model": model,
                            "k_rerank": k_rerank,
                            "qid": row.qid,
                            "query": row.query,
                            "mrr_before": row.mrr_before,
                            "mrr_after": row.mrr_after,
                            "mrr_delta": row.mrr_delta,
                        }
                    )
        highlight_path = OUT_DIR / "rerank_query_highlights.csv"
        pd.DataFrame(highlight_rows).to_csv(highlight_path, index=False)
        print(f"Wrote {highlight_path}")

    meta = {
        "reranker": reranker_name,
        "reranker_url": f"https://huggingface.co/{reranker_name}",
        "jina_listwise_max_docs": JINA_LISTWISE_MAX_DOCS if "jina-reranker" in reranker_name.lower() else None,
        "backbone_index": BACKBONE_INDEX,
        "backbone_models": {j.model_key: j.params for j in BACKBONE_JOBS},
        "k_retrieve": k_retrieve,
        "k_rerank_values": k_rerank_values,
        "num_topics": len(topics),
        "batch_size": batch_size,
        "device": resolved_device,
        "week18_metrics_csv": str(METRICS_CSV.relative_to(PROJECT)),
    }
    meta_path = OUT_DIR / "week23_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Week 23: rerank BM25/LM first-stage results with a CrossEncoder reranker.",
    )
    parser.add_argument(
        "--k-retrieve",
        type=int,
        default=1000,
        help="First-stage depth (max docs retrieved per query).",
    )
    parser.add_argument(
        "--k-rerank",
        type=int,
        nargs="+",
        default=[100, 500, 1000],
        help="Rerank the top K candidates (each value is a separate experiment).",
    )
    parser.add_argument("--max-topics", type=int, default=None, help="Use first N training queries (smoke test).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (CrossEncoder fallback only).")
    parser.add_argument("--reranker", type=str, default=DEFAULT_RERANKER, help="Hugging Face reranker model id.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detect if omitted).")
    parser.add_argument("--skip-rerank", action="store_true", help="Only run/evaluate first-stage retrieval.")
    args = parser.parse_args()

    if args.k_retrieve > 1000:
        raise ValueError("k-retrieve cannot exceed 1000 for this coursework setup.")
    for k in args.k_rerank:
        if k > args.k_retrieve:
            raise ValueError(f"k-rerank={k} cannot exceed k-retrieve={args.k_retrieve}")

    run_experiment(
        k_retrieve=args.k_retrieve,
        k_rerank_values=sorted(set(args.k_rerank)),
        max_topics=args.max_topics,
        batch_size=args.batch_size,
        reranker_name=args.reranker,
        device=args.device,
        skip_rerank=args.skip_rerank,
    )


if __name__ == "__main__":
    main()
