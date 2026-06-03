from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT_DIR = ROOT / "week20_output"
PLOT_DIR = OUT_DIR / "plots"

W20_MEASURES = frozenset(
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
W20_TUNE_OBJECTIVES = frozenset({"ndcg_cut.10", "recip_rank"})


def _load_week18():
    spec = importlib.util.spec_from_file_location("week18_ranking", W18_PATH)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_doc_store(path: Path) -> dict[str, str]:
    import json

    store: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            store[str(o["docno"])] = o.get("text", "")
    return store


def select_best_backbone(
    df: pd.DataFrame,
    index_specs: list[tuple[str, str]],
    tune_objective: str,
) -> dict[str, Any]:
    if tune_objective not in W20_TUNE_OBJECTIVES:
        raise ValueError(f"Invalid tune objective: {tune_objective}. Expected one of {sorted(W20_TUNE_OBJECTIVES)}")
    metric_col = f"mean_{tune_objective.replace('.', '_')}"
    if metric_col not in df.columns:
        raise ValueError(f"Missing required metric column in ranking_metrics.csv: {metric_col}")

    idx_to_tp = dict(index_specs)
    candidates = df[df["index"].isin(idx_to_tp) & df["model"].isin(["BM25", "DirichletLM"])].copy()
    if candidates.empty:
        raise ValueError("No valid Week 18 backbone candidates found in ranking_metrics.csv.")

    if "tune_metric" in candidates.columns:
        same_objective = candidates[candidates["tune_metric"].astype(str) == tune_objective]
        if not same_objective.empty:
            candidates = same_objective

    candidates[metric_col] = candidates[metric_col].astype(float)
    candidates["mean_retrieval_ms_per_query"] = candidates["mean_retrieval_ms_per_query"].astype(float)
    best = candidates.sort_values(
        [metric_col, "mean_retrieval_ms_per_query"],
        ascending=[False, True],
    ).iloc[0]

    model_name = str(best["model"])
    if model_name == "BM25":
        model_key = "bm25"
    elif model_name == "DirichletLM":
        model_key = "dirichlet_lm"
    else:
        raise ValueError(f"Unsupported model in ranking_metrics.csv: {model_name}")

    return {
        "index": str(best["index"]),
        "termpipeline": idx_to_tp[str(best["index"])],
        "model": model_name,
        "model_key": model_key,
        "best_params": json.loads(str(best["best_params_json"])),
        "week18_metric": float(best[metric_col]),
        "week18_mean_retrieval_ms": float(best["mean_retrieval_ms_per_query"]),
        "metric_col": metric_col,
    }


def evaluate_means(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, set(W20_MEASURES))
    per_q = ev.evaluate(run)
    keys = sorted({k for s in per_q.values() for k in s.keys()})
    return {mk: float(np.mean([per_q[q][mk] for q in per_q if mk in per_q[q]])) for mk in keys}


def results_to_run_dict(res: pd.DataFrame, topics: pd.DataFrame) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {str(q): {} for q in topics["qid"]}
    for row in res.itertuples(index=False):
        run[str(row.qid)][str(row.docno)] = float(row.score)
    return run


def run_and_score(
    pipe,
    topics: pd.DataFrame,
    qrels: dict[str, dict[str, int]],
) -> tuple[dict[str, float], float]:
    t0 = time.perf_counter()
    res = pipe.transform(topics)
    elapsed = time.perf_counter() - t0
    run = results_to_run_dict(res, topics)
    metrics = evaluate_means(qrels, run)
    ms_pq = elapsed / max(len(topics), 1) * 1000.0
    return metrics, ms_pq


def make_rm3_pipeline(
    index,
    model_key: str,
    backbone_params: dict[str, float],
    *,
    fb_terms: int,
    fb_docs: int,
    fb_lambda: float,
    k_first: int,
    k_final: int,
):
    import pyterrier as pt

    tok = pt.rewrite.tokenise()
    if model_key == "bm25":
        first = index.bm25(
            k1=float(backbone_params["k1"]),
            b=float(backbone_params["b"]),
            num_results=k_first,
        )
        second = index.bm25(
            k1=float(backbone_params["k1"]),
            b=float(backbone_params["b"]),
            num_results=k_final,
        )
    else:
        first = index.dirichlet_lm(mu=float(backbone_params["mu"]), num_results=k_first)
        second = index.dirichlet_lm(mu=float(backbone_params["mu"]), num_results=k_final)
    rm3 = index.rm3(fb_terms=fb_terms, fb_docs=fb_docs, fb_lambda=fb_lambda)
    return tok >> first >> rm3 >> second >> pt.rewrite.reset()


def make_bo1_pipeline(
    index,
    model_key: str,
    backbone_params: dict[str, float],
    *,
    fb_terms: int,
    fb_docs: int,
    k_first: int,
    k_final: int,
):
    """Bo1 PRF (Divergence from Randomness) - additional pseudo-feedback model beyond RM3."""
    import pyterrier as pt

    tok = pt.rewrite.tokenise()
    if model_key == "bm25":
        first = index.bm25(
            k1=float(backbone_params["k1"]),
            b=float(backbone_params["b"]),
            num_results=k_first,
        )
        second = index.bm25(
            k1=float(backbone_params["k1"]),
            b=float(backbone_params["b"]),
            num_results=k_final,
        )
    else:
        first = index.dirichlet_lm(mu=float(backbone_params["mu"]), num_results=k_first)
        second = index.dirichlet_lm(mu=float(backbone_params["mu"]), num_results=k_final)
    bo1 = index.bo1(fb_terms=fb_terms, fb_docs=fb_docs)
    return tok >> first >> bo1 >> second >> pt.rewrite.reset()


def make_baseline_pipe(index, model_key: str, backbone_params: dict[str, float], k_final: int):
    import pyterrier as pt

    tok = pt.rewrite.tokenise()
    if model_key == "bm25":
        r = index.bm25(
            k1=float(backbone_params["k1"]),
            b=float(backbone_params["b"]),
            num_results=k_final,
        )
    else:
        r = index.dirichlet_lm(mu=float(backbone_params["mu"]), num_results=k_final)
    return tok >> r


def expand_queries_gensim(
    topics: pd.DataFrame,
    kv,
    *,
    max_query_tokens: int = 10,
    neighbors_per_token: int = 2,
    min_sim: float = 0.35,
    max_added_terms: int = 12,
) -> pd.DataFrame:
    rows = []
    for row in topics.itertuples(index=False):
        q = str(row.query)
        toks = [t for t in q.lower().replace("?", " ").split() if t.isalnum()]
        added: list[str] = []
        seen = set(toks)
        for t in toks[:max_query_tokens]:
            if t not in kv:
                continue
            try:
                for w, sim in kv.most_similar(t, topn=neighbors_per_token + 5):
                    if sim < min_sim or w in seen:
                        continue
                    added.append(w)
                    seen.add(w)
                    if len(added) >= max_added_terms:
                        break
            except KeyError:
                continue
        new_q = (q + " " + " ".join(added)).strip()
        rows.append({"qid": row.qid, "query": new_q})
    return pd.DataFrame(rows)


def gensim_added_terms_per_query(
    topics: pd.DataFrame,
    kv,
    *,
    max_query_tokens: int = 10,
    neighbors_per_token: int = 2,
    min_sim: float = 0.35,
    max_added_terms: int = 12,
) -> pd.DataFrame:
    """Return original query text and space-separated expansion terms (for qualitative review)."""
    rows: list[dict[str, str]] = []
    for row in topics.itertuples(index=False):
        q = str(row.query)
        toks = [t for t in q.lower().replace("?", " ").split() if t.isalnum()]
        added: list[str] = []
        seen = set(toks)
        for t in toks[:max_query_tokens]:
            if t not in kv:
                continue
            try:
                for w, sim in kv.most_similar(t, topn=neighbors_per_token + 5):
                    if sim < min_sim or w in seen:
                        continue
                    added.append(w)
                    seen.add(w)
                    if len(added) >= max_added_terms:
                        break
            except KeyError:
                continue
        rows.append(
            {
                "qid": str(row.qid),
                "query": q,
                "added_terms": " ".join(added),
            }
        )
    return pd.DataFrame(rows)


def best_dirichlet_params(
    df: pd.DataFrame,
    index_folder: str,
    tune_objective: str,
) -> dict[str, float]:
    metric_col = f"mean_{tune_objective.replace('.', '_')}"
    sub = df[(df["index"] == index_folder) & (df["model"] == "DirichletLM")].copy()
    if sub.empty:
        raise ValueError(f"No DirichletLM row for index {index_folder}")
    if "tune_metric" in sub.columns:
        same = sub[sub["tune_metric"].astype(str) == tune_objective]
        if not same.empty:
            sub = same
    sub[metric_col] = sub[metric_col].astype(float)
    best = sub.sort_values(metric_col, ascending=False).iloc[0]
    return json.loads(str(best["best_params_json"]))


def try_load_gensim_models() -> dict[str, Any]:
    import gensim.downloader as api

    out: dict[str, Any] = {}
    print("Loading glove-wiki-gigaword-50 ...")
    out["glove_wiki_gigaword_50"] = api.load("glove-wiki-gigaword-50")
    if os.environ.get("SE_WEEK20_SKIP_WORD2VEC_GN", "").strip() != "1":
        try:
            print("Loading word2vec-google-news-300 (large) ...")
            out["word2vec_google_news_300"] = api.load("word2vec-google-news-300")
        except Exception as e:
            print(f"  skip word2vec-google-news-300: {e}")
    return out


def try_load_keybert():
    if os.environ.get("SE_WEEK20_SKIP_KEYBERT", "").strip() == "1":
        return None
    try:
        from keybert import KeyBERT

        return KeyBERT(model="all-MiniLM-L6-v2")
    except Exception as e:
        print(f"KeyBERT unavailable: {e}")
        return None


def expand_queries_keybert(
    topics: pd.DataFrame,
    baseline_pipe,
    doc_store: dict[str, str],
    kw_model,
    *,
    top_docs: int = 5,
    n_keywords: int = 8,
) -> pd.DataFrame:
    res = baseline_pipe.transform(topics)
    rows_out: list[dict[str, str]] = []
    for qid, group in res.groupby("qid"):
        g = group.copy()
        if "rank" in g.columns:
            g = g.sort_values("rank", ascending=True)
        else:
            g = g.sort_values("score", ascending=False)
        take = g.head(top_docs)
        texts = [doc_store.get(str(d), "")[:2500] for d in take["docno"].astype(str)]
        blob = "\n".join(t for t in texts if t)
        qrow = topics.loc[topics["qid"].astype(str) == str(qid), "query"].iloc[0]
        if not blob.strip() or kw_model is None:
            new_q = str(qrow)
        else:
            kws = kw_model.extract_keywords(blob, keyphrase_ngram_range=(1, 1), top_k=n_keywords)
            extra = " ".join(w for w, _s in kws)
            new_q = (str(qrow) + " " + extra).strip()
        rows_out.append({"qid": qid, "query": new_q})
    return pd.DataFrame(rows_out)


def plot_curve(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df[x].values, df[y].values, marker="o")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _tqdm(iterable, **kwargs):
    try:
        return tqdm(iterable, **kwargs)
    except Exception:
        return iterable


def main() -> None:
    import pyterrier as pt  # noqa: F401  - ensures PT symbols available in nested blocks

    w18 = _load_week18()
    w18.init_pyterrier()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    topics = w18.load_topics()
    lim = os.environ.get("SE_WEEK20_MAX_TOPICS", "").strip()
    if lim.isdigit():
        topics = topics.head(int(lim)).copy()
        print(f"Using first {len(topics)} topics (SE_WEEK20_MAX_TOPICS).")

    qrels_full = w18.load_qrels_dict()
    want = set(topics["qid"].astype(str))
    qrels = {q: qrels_full[q] for q in qrels_full if q in want}

    dfm = pd.read_csv(METRICS_CSV)
    index_specs = [
        ("index_stopwords", "Stopwords"),
        ("index_stopwords_stemming", "Stopwords,PorterStemmer"),
    ]

    tune_objective = os.environ.get("SE_WEEK20_TUNE_OBJECTIVE", "ndcg_cut.10").strip() or "ndcg_cut.10"
    if tune_objective not in W20_TUNE_OBJECTIVES:
        raise ValueError(
            f"Invalid SE_WEEK20_TUNE_OBJECTIVE={tune_objective}. "
            f"Expected one of {sorted(W20_TUNE_OBJECTIVES)}."
        )

    backbone = select_best_backbone(dfm, index_specs, tune_objective)
    idx_folder = str(backbone["index"])
    termpipe = str(backbone["termpipeline"])
    model_key = str(backbone["model_key"])
    params = dict(backbone["best_params"])
    print(
        "Selected Week 20 backbone from Week 18: "
        f"index={idx_folder}, model={backbone['model']} ({model_key}), "
        f"metric={backbone['metric_col']}={backbone['week18_metric']:.6f}, "
        f"mean_retrieval_ms={backbone['week18_mean_retrieval_ms']:.3f}"
    )

    doc_store = load_doc_store(DOCS_PATH)
    print(f"Loaded {len(doc_store)} document texts for KeyBERT.")

    results_rows: list[dict[str, Any]] = []
    plot_fb_terms_rows: list[dict[str, Any]] = []
    plot_fb_docs_rows: list[dict[str, Any]] = []

    resume_csv = os.environ.get("SE_WEEK20_RESUME_CSV", "").strip()
    skip_rm3 = os.environ.get("SE_WEEK20_SKIP_RM3", "").strip().lower() in ("1", "true", "yes")
    if resume_csv:
        resume_path = Path(resume_csv)
        if not resume_path.is_file():
            raise FileNotFoundError(f"SE_WEEK20_RESUME_CSV not found: {resume_path}")
        prev = pd.read_csv(resume_path)
        results_rows = prev.to_dict("records")
        print(f"Resumed {len(results_rows)} rows from {resume_path}")
        plot_terms_path = OUT_DIR / "plot_data_fb_terms_fixed_fbdocs10.csv"
        plot_docs_path = OUT_DIR / "plot_data_fb_docs_fixed_fbterms5.csv"
        if plot_terms_path.is_file():
            plot_fb_terms_rows = pd.read_csv(plot_terms_path).to_dict("records")
        if plot_docs_path.is_file():
            plot_fb_docs_rows = pd.read_csv(plot_docs_path).to_dict("records")

    k_first = 50
    k_final = 1000
    fb_lambda = 0.65
    tune_measure = tune_objective
    tune_key = tune_measure.replace(".", "_")

    # --- RM3 sweeps + baseline on the single selected backbone ---
    idx = w18.open_index(idx_folder, termpipe)
    ft_best, fd_best = 15, 10
    if skip_rm3 and results_rows:
        best_rows = [r for r in results_rows if str(r.get("experiment", "")).startswith("rm3_best_")]
        if not best_rows:
            raise ValueError("SE_WEEK20_SKIP_RM3=1 requires an rm3_best_* row in the resume CSV")
        best = best_rows[0]
        ft_best = int(float(best["fb_terms"]))
        fd_best = int(float(best["fb_docs"]))
        print(f"Skipping RM3 sweeps; using fb_terms={ft_best}, fb_docs={fd_best} from resume CSV.")
    elif skip_rm3:
        raise ValueError("SE_WEEK20_SKIP_RM3=1 requires SE_WEEK20_RESUME_CSV with prior RM3 results")

    if not skip_rm3:
        base = make_baseline_pipe(idx, model_key, params, k_final)
        print("Running baseline retrieval/scoring on selected backbone...")
        m, ms = run_and_score(base, topics, qrels)
        row = {
            "experiment": "baseline",
            "index": idx_folder,
            "model": model_key,
            "fb_terms": "",
            "fb_docs": "",
            "fb_lambda": "",
            "objective": tune_measure,
            "mean_response_time_ms": round(ms, 4),
        }
        row.update({f"mean_{k}": v for k, v in sorted(m.items())})
        results_rows.append(row)

        # (a) fb_terms sweep, fb_docs=10
        print("Starting RM3 sweep: varying fb_terms (fixed fb_docs=10)...")
        for ft in _tqdm((3, 5, 8, 10, 15, 20, 25), desc="RM3 sweep fb_terms", unit="cfg"):
            pipe = make_rm3_pipeline(
                idx,
                model_key,
                params,
                fb_terms=ft,
                fb_docs=10,
                fb_lambda=fb_lambda,
                k_first=k_first,
                k_final=k_final,
            )
            m, ms = run_and_score(pipe, topics, qrels)
            plot_fb_terms_rows.append(
                {
                    "index": idx_folder,
                    "model": model_key,
                    "objective": tune_measure,
                    "fb_terms": ft,
                    "fb_docs": 10,
                    "plot": "a_fb_terms",
                    f"val_{tune_measure}": m.get(tune_key, float("nan")),
                }
            )
            results_rows.append(
                {
                    "experiment": "rm3_sweep_fb_terms",
                    "index": idx_folder,
                    "model": model_key,
                    "fb_terms": ft,
                    "fb_docs": 10,
                    "fb_lambda": fb_lambda,
                    "objective": tune_measure,
                    "mean_response_time_ms": round(ms, 4),
                    **{f"mean_{k}": v for k, v in sorted(m.items())},
                }
            )

        # (b) fb_docs sweep, fb_terms=5
        print("Starting RM3 sweep: varying fb_docs (fixed fb_terms=5)...")
        for fd in _tqdm((3, 5, 8, 10, 15, 20), desc="RM3 sweep fb_docs", unit="cfg"):
            pipe = make_rm3_pipeline(
                idx,
                model_key,
                params,
                fb_terms=5,
                fb_docs=fd,
                fb_lambda=fb_lambda,
                k_first=k_first,
                k_final=k_final,
            )
            m, ms = run_and_score(pipe, topics, qrels)
            plot_fb_docs_rows.append(
                {
                    "index": idx_folder,
                    "model": model_key,
                    "objective": tune_measure,
                    "fb_terms": 5,
                    "fb_docs": fd,
                    "plot": "b_fb_docs",
                    f"val_{tune_measure}": m.get(tune_key, float("nan")),
                }
            )
            results_rows.append(
                {
                    "experiment": "rm3_sweep_fb_docs",
                    "index": idx_folder,
                    "model": model_key,
                    "fb_terms": 5,
                    "fb_docs": fd,
                    "fb_lambda": fb_lambda,
                    "objective": tune_measure,
                    "mean_response_time_ms": round(ms, 4),
                    **{f"mean_{k}": v for k, v in sorted(m.items())},
                }
            )

        # Best RM3 on grid for the single chosen objective.
        print("Starting RM3 joint tuning grid search...")
        best_obj = (-1.0, 10, 10)
        for ft in _tqdm((5, 10, 15), desc="RM3 joint grid", unit="fb_terms"):
            for fd in (5, 10):
                pipe = make_rm3_pipeline(
                    idx,
                    model_key,
                    params,
                    fb_terms=ft,
                    fb_docs=fd,
                    fb_lambda=fb_lambda,
                    k_first=k_first,
                    k_final=k_final,
                )
                m, ms = run_and_score(pipe, topics, qrels)
                obj = m.get(tune_key, 0.0)
                if obj > best_obj[0]:
                    best_obj = (obj, ft, fd)
                results_rows.append(
                    {
                        "experiment": "rm3_joint_tuning_cell",
                        "index": idx_folder,
                        "model": model_key,
                        "fb_terms": ft,
                        "fb_docs": fd,
                        "fb_lambda": fb_lambda,
                        "objective": tune_measure,
                        "mean_response_time_ms": round(ms, 4),
                        **{f"mean_{k}": v for k, v in sorted(m.items())},
                    }
                )

        _score, ft_best, fd_best = best_obj
        pipe = make_rm3_pipeline(
            idx,
            model_key,
            params,
            fb_terms=int(ft_best),
            fb_docs=int(fd_best),
            fb_lambda=fb_lambda,
            k_first=k_first,
            k_final=k_final,
        )
        m, ms = run_and_score(pipe, topics, qrels)
        results_rows.append(
            {
                "experiment": f"rm3_best_{tune_key}",
                "index": idx_folder,
                "model": model_key,
                "fb_terms": int(ft_best),
                "fb_docs": int(fd_best),
                "fb_lambda": fb_lambda,
                "objective": tune_measure,
                "mean_response_time_ms": round(ms, 4),
                **{f"mean_{k}": v for k, v in sorted(m.items())},
            }
        )

        bo1p = make_bo1_pipeline(
            idx,
            model_key,
            params,
            fb_terms=10,
            fb_docs=10,
            k_first=k_first,
            k_final=k_final,
        )
        m, ms = run_and_score(bo1p, topics, qrels)
        results_rows.append(
            {
                "experiment": "bo1_default_fb10_docs10",
                "index": idx_folder,
                "model": model_key,
                "fb_terms": 10,
                "fb_docs": 10,
                "objective": tune_measure,
                "mean_response_time_ms": round(ms, 4),
                **{f"mean_{k}": v for k, v in sorted(m.items())},
            }
        )

    # Re-run Dirichlet LM (+RM3) and GloVe QE when resuming after a partial failure.
    if skip_rm3:
        stale = ("dirichlet_lm", "rm3_best_dirichlet", "qe_gensim_glove_wiki_gigaword_50")
        results_rows = [
            r for r in results_rows if not str(r.get("experiment", "")).startswith(stale)
        ]

    lm_params = best_dirichlet_params(dfm, idx_folder, tune_objective)
    lm_base = make_baseline_pipe(idx, "dirichlet_lm", lm_params, k_final)
    print("Running Dirichlet LM baseline on selected index...")
    m_lm, ms_lm = run_and_score(lm_base, topics, qrels)
    results_rows.append(
        {
            "experiment": "dirichlet_lm_baseline",
            "index": idx_folder,
            "model": "dirichlet_lm",
            "fb_terms": "",
            "fb_docs": "",
            "fb_lambda": "",
            "objective": tune_measure,
            "mean_response_time_ms": round(ms_lm, 4),
            **{f"mean_{k}": v for k, v in sorted(m_lm.items())},
        }
    )

    print(
        f"Running Dirichlet LM + RM3 (fb_terms={ft_best}, fb_docs={fd_best}, lambda={fb_lambda})..."
    )
    lm_rm3 = make_rm3_pipeline(
        idx,
        "dirichlet_lm",
        lm_params,
        fb_terms=int(ft_best),
        fb_docs=int(fd_best),
        fb_lambda=fb_lambda,
        k_first=k_first,
        k_final=k_final,
    )
    m_lmr, ms_lmr = run_and_score(lm_rm3, topics, qrels)
    results_rows.append(
        {
            "experiment": f"rm3_best_dirichlet_lm_{tune_key}",
            "index": idx_folder,
            "model": "dirichlet_lm",
            "fb_terms": int(ft_best),
            "fb_docs": int(fd_best),
            "fb_lambda": fb_lambda,
            "objective": tune_measure,
            "mean_response_time_ms": round(ms_lmr, 4),
            **{f"mean_{k}": v for k, v in sorted(m_lmr.items())},
        }
    )

    # --- Embedding expansions (Kuzi-style static + KeyBERT pseudo-doc) ---
    print("Starting embedding-based query expansion runs...")
    gensim_models = try_load_gensim_models()
    kb = try_load_keybert()

    sample_n = int(os.environ.get("SE_WEEK20_GENSIM_SAMPLE_N", "50"))
    for emb_name, kv in _tqdm(gensim_models.items(), desc="Embedding QE models", unit="model"):
        if emb_name == "glove_wiki_gigaword_50":
            samples = gensim_added_terms_per_query(topics.head(sample_n), kv)
            sample_path = OUT_DIR / "gensim_expansion_samples.csv"
            samples.to_csv(sample_path, index=False)
            print(f"Wrote {len(samples)} GloVe expansion examples to {sample_path}")

        ex_topics = expand_queries_gensim(topics, kv)
        tok = pt.rewrite.tokenise()
        if model_key == "bm25":
            r = idx.bm25(
                k1=float(params["k1"]),
                b=float(params["b"]),
                num_results=k_final,
            )
        else:
            r = idx.dirichlet_lm(mu=float(params["mu"]), num_results=k_final)
        pipe = tok >> r
        m, ms = run_and_score(pipe, ex_topics, qrels)
        results_rows.append(
            {
                "experiment": f"qe_gensim_{emb_name}",
                "index": idx_folder,
                "model": model_key,
                "objective": tune_measure,
                "mean_response_time_ms": round(ms, 4),
                **{f"mean_{k}": v for k, v in sorted(m.items())},
            }
        )

    if kb is not None:
        print("Starting KeyBERT query expansion run...")
        base_for_feedback = make_baseline_pipe(idx, model_key, params, k_first)
        ex_topics = expand_queries_keybert(topics, base_for_feedback, doc_store, kb)
        tok = pt.rewrite.tokenise()
        if model_key == "bm25":
            r = idx.bm25(
                k1=float(params["k1"]),
                b=float(params["b"]),
                num_results=k_final,
            )
        else:
            r = idx.dirichlet_lm(mu=float(params["mu"]), num_results=k_final)
        pipe = tok >> r
        m, ms = run_and_score(pipe, ex_topics, qrels)
        results_rows.append(
            {
                "experiment": "qe_keybert_bert_minilm",
                "index": idx_folder,
                "model": model_key,
                "objective": tune_measure,
                "mean_response_time_ms": round(ms, 4),
                **{f"mean_{k}": v for k, v in sorted(m.items())},
            }
        )

    # --- Plots from sweep CSVs ---
    pdf_terms = pd.DataFrame(plot_fb_terms_rows)
    pdf_docs = pd.DataFrame(plot_fb_docs_rows)
    pdf_terms.to_csv(OUT_DIR / "plot_data_fb_terms_fixed_fbdocs10.csv", index=False)
    pdf_docs.to_csv(OUT_DIR / "plot_data_fb_docs_fixed_fbterms5.csv", index=False)

    sub_t = pdf_terms[(pdf_terms["index"] == idx_folder) & (pdf_terms["model"] == model_key)].sort_values("fb_terms")
    sub_d = pdf_docs[(pdf_docs["index"] == idx_folder) & (pdf_docs["model"] == model_key)].sort_values("fb_docs")
    col = f"val_{tune_measure}"
    safe = tune_measure.replace(".", "_")
    if not sub_t.empty and col in sub_t.columns:
        plot_curve(
            sub_t,
            "fb_terms",
            col,
            f"{idx_folder} {model_key}: fb_terms vs {tune_measure} (fb_docs=10)",
            PLOT_DIR / f"{idx_folder}_{model_key}_fb_terms_vs_{safe}.png",
        )
    if not sub_d.empty and col in sub_d.columns:
        plot_curve(
            sub_d,
            "fb_docs",
            col,
            f"{idx_folder} {model_key}: fb_docs vs {tune_measure} (fb_terms=5)",
            PLOT_DIR / f"{idx_folder}_{model_key}_fb_docs_vs_{safe}.png",
        )

    pd.DataFrame(results_rows).to_csv(OUT_DIR / "week20_results_table.csv", index=False)
    print(f"Wrote {OUT_DIR / 'week20_results_table.csv'}")
    print(f"Wrote plot CSVs and PNGs under {PLOT_DIR}")


if __name__ == "__main__":
    main()