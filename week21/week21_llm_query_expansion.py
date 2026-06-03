from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
W18_PATH = PROJECT / "week18" / "week18_ranking.py"
W20_PATH = PROJECT / "week20" / "week20_query_expansion.py"
OUT_DIR = ROOT / "week21_output"

STRATEGY_DIR_NAMES = {
    "zero_shot": "zero_shot",
    "few_shot": "few_shot",
    "chain_of_thought": "chain_of_thought",
}

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_OBJECTIVE = "ndcg_cut.10"
# Prompt/meta words only. Do not filter retrieval vocabulary (e.g. movie, history, date).
META_TERMS = frozenset(
    {
        "think",
        "okay",
        "user",
        "wants",
        "want",
        "expand",
        "expanded",
        "expansion",
        "query",
        "original",
        "asking",
        "reasoning",
        "thinking",
        "process",
        "analyze",
        "request",
        "task",
        "generate",
        "output",
        "only",
        "keywords",
        "keyword",
        "explanations",
        "none",
        "null",
        "internally",
        "identify",
        "then",
        "show",
    }
)

RM3_BEST = {"fb_terms": 15, "fb_docs": 10, "fb_lambda": 0.65, "k_first": 50}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()


def query_term_set(query: str) -> set[str]:
    return set(re.sub(r"[^a-z0-9\s]", " ", query.lower()).split())


def normalize_word_terms(text: str, max_terms: int, *, query: str = "") -> str:
    text = text.lower()
    text = re.sub(r"[\n;,]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    query_terms = query_term_set(query) if query else set()
    words: list[str] = []
    seen: set[str] = set()
    for word in text.split():
        if len(word) < 2 or word in seen or word in META_TERMS or word in query_terms:
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= max_terms:
            break
    return " ".join(words)


def clean_terms(text: str, max_terms: int, *, query: str = "") -> str:
    text = text.strip()
    if text.lower() in {"", "none", "null"}:
        return ""
    if "</think>" in text:
        text = re.sub(r"(?is).*?</think>", " ", text, count=1).strip()
    elif "<think>" in text:
        return ""

    marker = re.search(
        r"(?is)(?:expanded query|expansion|final answer|expansion terms only)\s*:\s*(.+)$",
        text,
    )
    if marker:
        text = marker.group(1)
    return normalize_word_terms(text, max_terms, query=query)


def has_repetitive_terms(terms: str) -> bool:
    words = terms.split()
    if len(words) < 2:
        return False
    return max(words.count(w) for w in set(words)) > 1 and max(words.count(w) for w in set(words)) / len(words) > 0.34


def prompt_messages(strategy: str, query: str) -> list[dict[str, Any]]:
    system = (
        "You generate query expansion terms for Wikipedia passage retrieval with BM25. "
        "Output exactly 5 to 8 additional keywords or short noun phrases separated by spaces. "
        "Use vocabulary likely to appear in Wikipedia articles about the answer. "
        "Prefer answer entities (people, places, titles, events) when the query asks who/what/where/when. "
        "Do not invent dates, locations, or names you are unsure about. "
        "Do not repeat words from the original query. Do not write sentences or explanations."
    )
    if strategy == "zero_shot":
        user = f"Original query: {query}\nExpansion terms only:"
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]

    if strategy == "few_shot":
        examples = (
            "Original query: what country hosted the 2014 winter olympics\n"
            "Expansion terms only: sochi russia olympic games host city venue\n"
            "Original query: who wrote pride and prejudice\n"
            "Expansion terms only: jane austen author novel literature regency england\n"
            "Original query: how long does it take light from sun to reach earth\n"
            "Expansion terms only: sunlight travel time astronomy solar radiation minutes distance"
        )
        user = f"{examples}\nOriginal query: {query}\nExpansion terms only:"
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]

    if strategy == "chain_of_thought":
        user = (
            "Internally identify the main entity, intent, answer type, and related vocabulary. "
            "Then output only the expansion terms. Do not show reasoning.\n"
            f"Original query: {query}\nExpansion terms only:"
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ]

    raise ValueError(f"Unknown prompting strategy: {strategy}")


def torch_dtype_from_name(name: str):
    if name == "auto":
        return "auto"
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def load_local_model(
    model_id: str,
    *,
    device_map: str,
    dtype: str,
    quantization: str,
    local_files_only: bool,
):
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    except ImportError:
        raise SystemExit("Install local inference dependencies with: python -m pip install -r requirements.txt")

    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    if quantization == "4bit":
        import torch

        if torch.version.cuda == "13.2" and "BNB_CUDA_VERSION" not in os.environ:
            os.environ["BNB_CUDA_VERSION"] = "130"

        compute_dtype = torch.bfloat16 if dtype in {"auto", "bfloat16"} else torch_dtype_from_name(dtype)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "none":
        kwargs["torch_dtype"] = torch_dtype_from_name(dtype)
    else:
        raise ValueError(f"Unsupported quantization: {quantization}")

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    except TypeError:
        if "torch_dtype" in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return processor, model


def load_vllm_model(
    model_id: str,
    *,
    dtype: str,
    quantization: str,
    local_files_only: bool,
    max_model_len: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
):
    try:
        import torch
        from transformers import AutoProcessor
        from vllm import LLM
    except ImportError:
        raise SystemExit(
            "vLLM is not available in this Python environment. "
            "Install and run this backend under Linux/WSL2, or use --backend transformers on native Windows."
        )

    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"

    if quantization == "4bit" and torch.version.cuda == "13.2" and "BNB_CUDA_VERSION" not in os.environ:
        os.environ["BNB_CUDA_VERSION"] = "130"

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16" if dtype == "auto" else dtype,
        "trust_remote_code": True,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    if quantization == "4bit":
        kwargs["quantization"] = "bitsandbytes"
    elif quantization != "none":
        raise ValueError(f"Unsupported quantization: {quantization}")

    llm = LLM(**kwargs)
    return processor, llm


def input_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return model.device


def generate_local(
    processor,
    model,
    *,
    strategy: str,
    query: str,
    max_terms: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    enable_thinking: bool,
) -> tuple[str, str, float]:
    import torch

    t0 = time.perf_counter()
    messages = prompt_messages(strategy, query)
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    inputs = inputs.to(input_device(model))

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": processor.tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    else:
        generation_kwargs.update({"do_sample": False})

    with torch.inference_mode():
        outputs = model.generate(**inputs, **generation_kwargs)

    input_length = inputs["input_ids"].shape[-1]
    raw_text = processor.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return raw_text, elapsed_ms


def prompt_text(processor, strategy: str, query: str, *, enable_thinking: bool) -> str:
    return processor.apply_chat_template(
        prompt_messages(strategy, query),
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=enable_thinking,
    )


def generate_vllm_batch(
    processor,
    llm,
    jobs: list[tuple[str, str]],
    *,
    strategy: str,
    max_terms: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    enable_thinking: bool,
    feedback_vocab: dict[str, set[str]] | None,
    grounded: bool,
) -> list[tuple[str, str, float]]:
    from vllm import SamplingParams

    prompts = [prompt_text(processor, strategy, query, enable_thinking=enable_thinking) for _qid, query in jobs]
    params = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=temperature if do_sample else 0.0,
        top_p=top_p,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed_ms_per_query = (time.perf_counter() - t0) * 1000.0 / max(len(jobs), 1)
    rows: list[tuple[str, str, float]] = []
    for output, (qid, query) in zip(outputs, jobs):
        raw_text = output.outputs[0].text.strip() if output.outputs else ""
        terms = finalize_terms(
            raw_text,
            query=query,
            max_terms=max_terms,
            feedback_vocab=feedback_vocab,
            qid=qid,
            grounded=grounded,
        )
        rows.append((raw_text, terms, elapsed_ms_per_query))
    return rows


def read_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[str(row["qid"])] = row
    return out


def append_cache(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def is_bad_cached_row(row: dict[str, Any]) -> bool:
    expanded = str(row.get("expanded_terms", "")).strip().lower()
    raw = str(row.get("raw_response", "")).strip().lower()
    if not expanded or expanded in {"none", "null"}:
        return True
    if raw in {"", "none", "null"}:
        return True
    if "thinking process" in raw or "<think>" in raw:
        return True
    if len(expanded.split()) < 3:
        return True
    if has_repetitive_terms(expanded):
        return True
    query_terms = query_term_set(str(row.get("query", "")))
    expanded_terms = expanded.split()
    if expanded_terms and query_terms:
        overlap = sum(1 for term in expanded_terms if term in query_terms)
        if overlap / len(expanded_terms) > 0.4:
            return True
    return False


def build_expanded_query(query: str, expanded_terms: str) -> str:
    terms = expanded_terms.strip()
    if not terms or terms.lower() in {"none", "null"}:
        return query.strip()
    if len(terms.split()) < 3 or has_repetitive_terms(terms):
        return query.strip()
    return f"{query.strip()} {terms}".strip()


def doc_vocab_from_texts(texts: list[str]) -> set[str]:
    vocab: set[str] = set()
    for text in texts:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        vocab.update(word for word in cleaned.split() if len(word) >= 2)
    return vocab


def filter_terms_to_vocab(terms: str, vocab: set[str], max_terms: int) -> str:
    if not terms or not vocab:
        return terms
    kept: list[str] = []
    seen: set[str] = set()
    for word in terms.split():
        if word in seen or word not in vocab:
            continue
        seen.add(word)
        kept.append(word)
        if len(kept) >= max_terms:
            break
    return " ".join(kept)


def build_feedback_vocab(
    baseline_pipe,
    topics: pd.DataFrame,
    doc_store: dict[str, str],
    *,
    top_docs: int = 5,
) -> dict[str, set[str]]:
    res = baseline_pipe.transform(topics)
    vocab_by_qid: dict[str, set[str]] = {}
    for qid, group in res.groupby("qid"):
        docnos = (
            group.sort_values("score", ascending=False)["docno"]
            .astype(str)
            .head(top_docs)
            .tolist()
        )
        texts = [doc_store.get(docno, "") for docno in docnos if doc_store.get(docno, "")]
        vocab_by_qid[str(qid)] = doc_vocab_from_texts(texts)
    return vocab_by_qid


def finalize_terms(
    raw_text: str,
    *,
    query: str,
    max_terms: int,
    feedback_vocab: dict[str, set[str]] | None,
    qid: str,
    grounded: bool,
) -> str:
    terms = clean_terms(raw_text, max_terms, query=query)
    if grounded and feedback_vocab is not None:
        vocab = feedback_vocab.get(qid, set())
        terms = filter_terms_to_vocab(terms, vocab, max_terms)
    return terms


def repair_cache_file(path: Path, max_terms: int) -> None:
    if not path.is_file():
        raise SystemExit(f"Cache file not found: {path}")
    repaired: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            query = str(row.get("query", ""))
            raw = str(row.get("raw_response", ""))
            row["expanded_terms"] = clean_terms(raw, max_terms, query=query)
            row["needs_regeneration"] = is_bad_cached_row(row)
            repaired.append(row)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in repaired),
        encoding="utf-8",
    )
    print(f"Repaired {len(repaired)} rows in {path}")


def expand_topics(
    topics: pd.DataFrame,
    *,
    processor,
    model,
    model_id: str,
    strategy: str,
    max_terms: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    quantization: str,
    enable_thinking: bool,
    regenerate_cache: bool,
    feedback_vocab: dict[str, set[str]] | None,
    grounded: bool,
) -> tuple[pd.DataFrame, float]:
    strategy_dir = OUT_DIR / STRATEGY_DIR_NAMES[strategy]
    strategy_dir.mkdir(parents=True, exist_ok=True)
    slug = f"local_{quantization}_{model_slug(model_id)}"
    cache_path = strategy_dir / f"llm_expansions_{slug}.jsonl"
    cache = {} if regenerate_cache else read_cache(cache_path)
    rows: list[dict[str, Any]] = []

    for row in tqdm(topics.itertuples(index=False), total=len(topics), desc=strategy, unit="query"):
        qid = str(row.qid)
        query = str(row.query)
        cached = cache.get(qid)
        if cached is not None and is_bad_cached_row(cached):
            cached = None
        if cached is not None and grounded and feedback_vocab is not None:
            cached = dict(cached)
            cached["expanded_terms"] = finalize_terms(
                str(cached.get("raw_response", "")),
                query=query,
                max_terms=max_terms,
                feedback_vocab=feedback_vocab,
                qid=qid,
                grounded=True,
            )
        if cached is None:
            raw_text, prompt_ms = generate_local(
                processor,
                model,
                strategy=strategy,
                query=query,
                max_terms=max_terms,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                enable_thinking=enable_thinking,
            )
            terms = finalize_terms(
                raw_text,
                query=query,
                max_terms=max_terms,
                feedback_vocab=feedback_vocab,
                qid=qid,
                grounded=grounded,
            )
            cached = {
                "qid": qid,
                "strategy": strategy,
                "provider": "local",
                "quantization": quantization,
                "model": model_id,
                "query": query,
                "raw_response": raw_text,
                "expanded_terms": terms,
                "prompt_ms": round(prompt_ms, 3),
            }
            append_cache(cache_path, cached)
            cache[qid] = cached
        rows.append(cached)

    expanded = pd.DataFrame(
        {
            "qid": [r["qid"] for r in rows],
            "query": [
                build_expanded_query(str(r["query"]), str(r.get("expanded_terms", "")))
                for r in rows
            ],
        }
    )
    prompt_times = [float(r.get("prompt_ms", 0.0)) for r in rows]
    return expanded, sum(prompt_times) / max(len(prompt_times), 1)


def expand_topics_vllm(
    topics: pd.DataFrame,
    *,
    processor,
    llm,
    model_id: str,
    strategy: str,
    max_terms: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    quantization: str,
    enable_thinking: bool,
    batch_size: int,
    regenerate_cache: bool,
    feedback_vocab: dict[str, set[str]] | None,
    grounded: bool,
) -> tuple[pd.DataFrame, float]:
    strategy_dir = OUT_DIR / STRATEGY_DIR_NAMES[strategy]
    strategy_dir.mkdir(parents=True, exist_ok=True)
    slug = f"vllm_{quantization}_{model_slug(model_id)}"
    cache_path = strategy_dir / f"llm_expansions_{slug}.jsonl"
    cache = {} if regenerate_cache else read_cache(cache_path)
    rows: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []

    def flush_pending() -> None:
        if not pending:
            return
        generated = generate_vllm_batch(
            processor,
            llm,
            pending,
            strategy=strategy,
            max_terms=max_terms,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            enable_thinking=enable_thinking,
            feedback_vocab=feedback_vocab,
            grounded=grounded,
        )
        for (qid, query), (raw_text, terms, prompt_ms) in zip(pending, generated):
            cached = {
                "qid": qid,
                "strategy": strategy,
                "provider": "local",
                "backend": "vllm",
                "quantization": quantization,
                "model": model_id,
                "query": query,
                "raw_response": raw_text,
                "expanded_terms": terms,
                "prompt_ms": round(prompt_ms, 3),
            }
            append_cache(cache_path, cached)
            cache[qid] = cached
            rows.append(cached)
        pending.clear()

    for row in tqdm(topics.itertuples(index=False), total=len(topics), desc=f"{strategy}/vllm", unit="query"):
        qid = str(row.qid)
        query = str(row.query)
        cached = cache.get(qid)
        if cached is not None and is_bad_cached_row(cached):
            cached = None
        if cached is not None and grounded and feedback_vocab is not None:
            cached = dict(cached)
            cached["expanded_terms"] = finalize_terms(
                str(cached.get("raw_response", "")),
                query=query,
                max_terms=max_terms,
                feedback_vocab=feedback_vocab,
                qid=qid,
                grounded=True,
            )
        if cached is None:
            pending.append((qid, query))
            if len(pending) >= batch_size:
                flush_pending()
        else:
            rows.append(cached)

    flush_pending()
    rows_by_qid = {str(r["qid"]): r for r in rows}
    ordered_rows = [rows_by_qid[str(row.qid)] for row in topics.itertuples(index=False)]
    expanded = pd.DataFrame(
        {
            "qid": [r["qid"] for r in ordered_rows],
            "query": [
                build_expanded_query(str(r["query"]), str(r.get("expanded_terms", "")))
                for r in ordered_rows
            ],
        }
    )
    prompt_times = [float(r.get("prompt_ms", 0.0)) for r in ordered_rows]
    return expanded, sum(prompt_times) / max(len(prompt_times), 1)


def metric_row(
    *,
    experiment: str,
    model: str,
    prompt_ms: float,
    retrieval_ms: float,
    metrics: dict[str, float],
) -> dict[str, Any]:
    row = {
        "experiment": experiment,
        "llm_model": model,
        "mean_prompt_time_ms": round(prompt_ms, 4),
        "mean_retrieval_time_ms": round(retrieval_ms, 4),
    }
    row.update({f"mean_{k}": v for k, v in sorted(metrics.items())})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 21 local Qwen query expansion with 4-bit quantization.")
    parser.add_argument("--model", default=os.environ.get("SE_WEEK21_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--backend",
        default=os.environ.get("SE_WEEK21_BACKEND", "vllm"),
        choices=["vllm", "transformers"],
        help="Inference backend. vLLM is faster but requires Linux/WSL2; Transformers works on native Windows.",
    )
    parser.add_argument("--start-topic", type=int, default=int(os.environ.get("SE_WEEK21_START_TOPIC", "0")))
    parser.add_argument("--max-topics", type=int, default=int(os.environ.get("SE_WEEK21_MAX_TOPICS", "0")))
    parser.add_argument("--max-terms", type=int, default=int(os.environ.get("SE_WEEK21_MAX_TERMS", "6")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("SE_WEEK21_MAX_NEW_TOKENS", "64")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("SE_WEEK21_TEMPERATURE", "0.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("SE_WEEK21_TOP_P", "0.8")))
    parser.add_argument("--device-map", default=os.environ.get("SE_WEEK21_DEVICE_MAP", "auto"))
    parser.add_argument(
        "--dtype",
        default=os.environ.get("SE_WEEK21_DTYPE", "bfloat16"),
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    parser.add_argument("--quantization", default="4bit", choices=["4bit", "none"])
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("SE_WEEK21_BATCH_SIZE", "16")))
    parser.add_argument("--max-model-len", type=int, default=int(os.environ.get("SE_WEEK21_MAX_MODEL_LEN", "2048")))
    parser.add_argument("--max-num-seqs", type=int, default=int(os.environ.get("SE_WEEK21_MAX_NUM_SEQS", "32")))
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.environ.get("SE_WEEK21_GPU_MEMORY_UTILIZATION", "0.85")),
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Enable stochastic sampling (default is greedy decoding for stable expansions).",
    )
    parser.add_argument(
        "--regenerate-cache",
        action="store_true",
        help="Ignore existing expansion caches and regenerate all LLM outputs.",
    )
    parser.add_argument(
        "--score-rm3-baseline",
        action="store_true",
        help="Also score tuned RM3+BM25 from Week 20 for comparison.",
    )
    parser.add_argument(
        "--no-grounded",
        action="store_true",
        help="Disable filtering expansion terms to vocabulary from top baseline documents.",
    )
    parser.add_argument(
        "--feedback-docs",
        type=int,
        default=int(os.environ.get("SE_WEEK21_FEEDBACK_DOCS", "5")),
        help="Number of top baseline documents used to build the feedback vocabulary.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen thinking mode. Disabled by default for concise query expansion.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only an already downloaded Hugging Face model.",
    )
    parser.add_argument(
        "--repair-cache",
        type=Path,
        help="Repair an existing expansion cache using the current cleaner without running inference.",
    )
    parser.add_argument(
        "--rescore-only",
        action="store_true",
        help="Re-apply term cleaning/grounding to cached LLM outputs and score without running inference.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot", "few_shot", "chain_of_thought"],
        choices=["zero_shot", "few_shot", "chain_of_thought"],
    )
    args = parser.parse_args()

    if args.repair_cache is not None:
        repair_cache_file(args.repair_cache, args.max_terms)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.rescore_only:
        args.regenerate_cache = False

    w18 = _load_module(W18_PATH, "week18_ranking")
    w20 = _load_module(W20_PATH, "week20_query_expansion")
    w18.init_pyterrier()

    topics = w18.load_topics()
    if args.start_topic > 0:
        topics = topics.iloc[args.start_topic:].copy()
    if args.max_topics > 0:
        topics = topics.head(args.max_topics).copy()

    qrels_full = w18.load_qrels_dict()
    topic_ids = set(topics["qid"].astype(str))
    qrels = {qid: qrels_full[qid] for qid in qrels_full if qid in topic_ids}

    backbone = w20.select_best_backbone(
        pd.read_csv(PROJECT / "week18" / "week18_output" / "ranking_metrics.csv"),
        [("index_stopwords", "Stopwords"), ("index_stopwords_stemming", "Stopwords,PorterStemmer")],
        DEFAULT_OBJECTIVE,
    )
    idx = w18.open_index(backbone["index"], backbone["termpipeline"])
    baseline_pipe = w20.make_baseline_pipe(
        idx,
        backbone["model_key"],
        backbone["best_params"],
        k_final=1000,
    )

    rows: list[dict[str, Any]] = []
    baseline_metrics, baseline_retrieval_ms = w20.run_and_score(baseline_pipe, topics, qrels)
    rows.append(
        metric_row(
            experiment="baseline_no_query_expansion",
            model="",
            prompt_ms=0.0,
            retrieval_ms=baseline_retrieval_ms,
            metrics=baseline_metrics,
        )
    )

    grounded = not args.no_grounded
    feedback_vocab: dict[str, set[str]] | None = None
    if grounded:
        doc_store = w20.load_doc_store(PROJECT / "docs2.jsonl")
        print(
            f"Building feedback vocabulary from top {args.feedback_docs} baseline documents per query ..."
        )
        feedback_vocab = build_feedback_vocab(
            baseline_pipe,
            topics,
            doc_store,
            top_docs=args.feedback_docs,
        )

    if args.score_rm3_baseline:
        rm3_pipe = w20.make_rm3_pipeline(
            idx,
            backbone["model_key"],
            backbone["best_params"],
            fb_terms=RM3_BEST["fb_terms"],
            fb_docs=RM3_BEST["fb_docs"],
            fb_lambda=RM3_BEST["fb_lambda"],
            k_first=RM3_BEST["k_first"],
            k_final=1000,
        )
        rm3_metrics, rm3_retrieval_ms = w20.run_and_score(rm3_pipe, topics, qrels)
        rows.append(
            metric_row(
                experiment="rm3_best_baseline",
                model="",
                prompt_ms=0.0,
                retrieval_ms=rm3_retrieval_ms,
                metrics=rm3_metrics,
            )
        )

    if args.regenerate_cache:
        for strategy in args.strategies:
            strategy_dir = OUT_DIR / STRATEGY_DIR_NAMES[strategy]
            slug = f"{args.backend}_{args.quantization}_{model_slug(args.model)}"
            cache_path = strategy_dir / f"llm_expansions_{slug}.jsonl"
            if cache_path.is_file():
                cache_path.unlink()
                print(f"Removed cache {cache_path}")

    slug = f"{args.backend}_{args.quantization}_{model_slug(args.model)}"

    if args.rescore_only:
        expansion_rows: list[pd.DataFrame] = []
        for strategy in args.strategies:
            cache_path = OUT_DIR / STRATEGY_DIR_NAMES[strategy] / f"llm_expansions_{slug}.jsonl"
            if not cache_path.is_file():
                raise SystemExit(f"Missing cache for rescore: {cache_path}")
            cache = read_cache(cache_path)
            expanded_rows_strategy: list[dict[str, str]] = []
            for row in topics.itertuples(index=False):
                qid = str(row.qid)
                query = str(row.query)
                cached = cache.get(qid, {})
                terms = finalize_terms(
                    str(cached.get("raw_response", "")),
                    query=query,
                    max_terms=args.max_terms,
                    feedback_vocab=feedback_vocab,
                    qid=qid,
                    grounded=grounded,
                )
                expanded_rows_strategy.append(
                    {
                        "qid": qid,
                        "query": build_expanded_query(query, terms),
                    }
                )
            expanded_topics = pd.DataFrame(expanded_rows_strategy)
            prompt_ms = float(
                np.mean([float(cache.get(str(row.qid), {}).get("prompt_ms", 0.0)) for row in topics.itertuples(index=False)])
            ) if cache else 0.0
            metrics, retrieval_ms = w20.run_and_score(baseline_pipe, expanded_topics, qrels)
            rows.append(
                metric_row(
                    experiment=f"llm_{strategy}",
                    model=args.model,
                    prompt_ms=prompt_ms,
                    retrieval_ms=retrieval_ms,
                    metrics=metrics,
                )
            )
            expanded_topics.assign(strategy=strategy).to_csv(
                OUT_DIR / STRATEGY_DIR_NAMES[strategy] / f"expanded_topics_{slug}.csv",
                index=False,
            )
            expansion_rows.append(expanded_topics.assign(strategy=strategy))
        pd.DataFrame(rows).to_csv(OUT_DIR / "week21_results_table.csv", index=False)
        if expansion_rows:
            pd.concat(expansion_rows, ignore_index=True).to_csv(
                OUT_DIR / "expanded_topics_all_strategies.csv", index=False
            )
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"Rescored outputs under {OUT_DIR}")
        return

    if args.backend == "vllm":
        processor, model = load_vllm_model(
            args.model,
            dtype=args.dtype,
            quantization=args.quantization,
            local_files_only=args.local_files_only,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    else:
        processor, model = load_local_model(
            args.model,
            device_map=args.device_map,
            dtype=args.dtype,
            quantization=args.quantization,
            local_files_only=args.local_files_only,
        )

    expansion_rows: list[pd.DataFrame] = []
    for strategy in args.strategies:
        if args.backend == "vllm":
            expanded_topics, prompt_ms = expand_topics_vllm(
                topics,
                processor=processor,
                llm=model,
                model_id=args.model,
                strategy=strategy,
                max_terms=args.max_terms,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.sample,
                quantization=args.quantization,
                enable_thinking=args.enable_thinking,
                batch_size=args.batch_size,
                regenerate_cache=args.regenerate_cache,
                feedback_vocab=feedback_vocab,
                grounded=grounded,
            )
        else:
            expanded_topics, prompt_ms = expand_topics(
                topics,
                processor=processor,
                model=model,
                model_id=args.model,
                strategy=strategy,
                max_terms=args.max_terms,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.sample,
                quantization=args.quantization,
                enable_thinking=args.enable_thinking,
                regenerate_cache=args.regenerate_cache,
                feedback_vocab=feedback_vocab,
                grounded=grounded,
            )
        metrics, retrieval_ms = w20.run_and_score(baseline_pipe, expanded_topics, qrels)
        rows.append(
            metric_row(
                experiment=f"llm_{strategy}",
                model=args.model,
                prompt_ms=prompt_ms,
                retrieval_ms=retrieval_ms,
                metrics=metrics,
            )
        )
        expanded_topics.assign(strategy=strategy).to_csv(
            OUT_DIR / STRATEGY_DIR_NAMES[strategy] / f"expanded_topics_{slug}.csv", index=False
        )
        expansion_rows.append(expanded_topics.assign(strategy=strategy))

    pd.DataFrame(rows).to_csv(OUT_DIR / "week21_results_table.csv", index=False)
    if expansion_rows:
        pd.concat(expansion_rows, ignore_index=True).to_csv(
            OUT_DIR / "expanded_topics_all_strategies.csv", index=False
        )
    meta = {
        "provider": "local",
        "backend": args.backend,
        "model": args.model,
        "quantization": args.quantization,
        "strategies": args.strategies,
        "start_topic": args.start_topic,
        "max_terms": args.max_terms,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "do_sample": args.sample,
        "regenerate_cache": args.regenerate_cache,
        "grounded": grounded,
        "feedback_docs": args.feedback_docs,
        "enable_thinking": args.enable_thinking,
        "device_map": args.device_map,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "num_topics": len(topics),
        "backbone": backbone,
    }
    (OUT_DIR / "week21_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote outputs under {OUT_DIR}")


if __name__ == "__main__":
    main()
