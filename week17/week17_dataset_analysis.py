from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _resolve_data_root(script_dir: Path) -> Path:
    if (script_dir / "docs2.jsonl").is_file():
        return script_dir
    if (script_dir.parent / "docs2.jsonl").is_file():
        return script_dir.parent
    return script_dir


ROOT = Path(__file__).resolve().parent
DATA_ROOT = _resolve_data_root(ROOT)
DOCS_PATH = DATA_ROOT / "docs2.jsonl"
QUERIES_PATH = DATA_ROOT / "train_queries.csv"
OUT_DIR = ROOT / "week17_output"


def _word_len(s: str) -> int:
    return len(s.split())


def _summary_stats(values: list[int]) -> dict[str, float]:
    if not values:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
            "mean": float("nan"),
        }
    return {
        "min": float(min(values)),
        "max": float(max(values)),
        "median": float(statistics.median(values)),
        "mean": float(statistics.fmean(values)),
    }


def load_document_lengths(docs_path: Path) -> tuple[list[int], list[int]]:
    """Return (word_lengths, char_lengths) per document, streaming JSONL."""
    words: list[int] = []
    chars: list[int] = []
    with docs_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj["text"]
            words.append(_word_len(text))
            chars.append(len(text))
    return words, chars


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qdf = pd.read_csv(QUERIES_PATH)
    if "text" not in qdf.columns:
        raise ValueError("train_queries.csv must contain a column named 'text'")
    query_word_lens = [_word_len(str(t)) for t in qdf["text"]]
    query_char_lens = [len(str(t)) for t in qdf["text"]]

    doc_word_lens, doc_char_lens = load_document_lengths(DOCS_PATH)

    n_docs = len(doc_word_lens)
    n_queries = len(qdf)

    rows = [
        {
            "unit": "queries",
            "count": n_queries,
            "metric": "words",
            **_summary_stats(query_word_lens),
        },
        {
            "unit": "queries",
            "count": n_queries,
            "metric": "characters",
            **_summary_stats(query_char_lens),
        },
        {
            "unit": "documents",
            "count": n_docs,
            "metric": "words",
            **_summary_stats(doc_word_lens),
        },
        {
            "unit": "documents",
            "count": n_docs,
            "metric": "characters",
            **_summary_stats(doc_char_lens),
        },
    ]
    summary_df = pd.DataFrame(rows)
    summary_path = OUT_DIR / "dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Dataset summary (see also", summary_path, ")")
    print(f"  Documents: {n_docs}")
    print(f"  Training queries: {n_queries}")
    print()
    print(summary_df.to_string(index=False))

    # Histograms / box plots for report figures
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].hist(doc_word_lens, bins=60, color="steelblue", edgecolor="black", alpha=0.75)
    axes[0, 0].set_title("Document length distribution (words)")
    axes[0, 0].set_xlabel("Words per document")
    axes[0, 0].set_ylabel("Count")

    axes[0, 1].boxplot(doc_word_lens, vert=True)
    axes[0, 1].set_title("Document lengths (words)")
    axes[0, 1].set_xticklabels(["Documents"])

    axes[1, 0].hist(query_word_lens, bins=40, color="darkseagreen", edgecolor="black", alpha=0.75)
    axes[1, 0].set_title("Query length distribution (words)")
    axes[1, 0].set_xlabel("Words per query")
    axes[1, 0].set_ylabel("Count")

    axes[1, 1].boxplot(query_word_lens, vert=True)
    axes[1, 1].set_title("Query lengths (words)")
    axes[1, 1].set_xticklabels(["Queries"])

    plt.tight_layout()
    fig_path = OUT_DIR / "length_distributions.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print()
    print("Saved figure:", fig_path)


if __name__ == "__main__":
    main()
