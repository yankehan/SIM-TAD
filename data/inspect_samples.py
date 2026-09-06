import argparse
import csv
import json
import os
import statistics as st
from collections import Counter
from typing import Any, Dict, List
import numpy as np
def _dataset_default_paths(script_dir: str):
    return [
        os.path.join(script_dir, "../restaurant_review.npy"),
        os.path.join(script_dir, "../sms_spam.npy"),
        os.path.join(script_dir, "../grammar.npy"),
    ]
def _safe_mean(values):
    return (sum(values) / len(values)) if values else 0.0
def _format_ratio(x: float):
    return f"{x * 100:.2f}%"
def _color(s: str, enable: bool, code: str):
    if not enable:
        return s
    return f"\x1b[{code}m{s}\x1b[0m"
def render_inline(tokens, labels, enable_color: bool):
    parts = []
    for t, y in zip(tokens, labels):
        if int(y) == 1:
            parts.append(_color(f"[{t}]", enable_color, "31"))
        else:
            parts.append(t)
    return " ".join(parts)
def print_example(idx, sentence, tokens, labels, enable_color: bool, out=print):
    sent_y = 1 if any(int(x) == 1 for x in labels) else 0
    tag = _color("ANOM", enable_color, "31") if sent_y == 1 else _color("NORM", enable_color, "32")
    out(f"\n--- Example idx={idx} ({tag}) ---")
    if sentence is not None:
        out(f"sentence: {sentence}")
    out(f"n_tokens: {len(tokens)}")
    anomaly_pos = [i for i, y in enumerate(labels) if int(y) == 1]
    out(f"anomaly_positions: {anomaly_pos}")
    out("inline:")
    out(render_inline(tokens, labels, enable_color=enable_color))
    out("tokens (pos, token, label):")
    width = max(2, len(str(len(tokens) - 1)))
    for i, (t, y) in enumerate(zip(tokens, labels)):
        t_show = _color(t, enable_color, "31") if int(y) == 1 else t
        out(f"  {i:>{width}d}  {t_show}  {int(y)}")
def summarize_dataset(name: str, data: dict, out=print):
    tokens = data["tokens"]
    labels = data["labels"]
    lens = [len(s) for s in tokens]
    flat = [int(x) for sent in labels for x in sent]
    token_counts = Counter(flat)
    sent_y = [1 if any(int(x) == 1 for x in sent) else 0 for sent in labels]
    sent_counts = Counter(sent_y)
    out("=" * 72)
    out(f"Dataset: {name}")
    out(f"keys: {list(data.keys())}")
    out(f"n_sentences: {len(tokens)}")
    out(
        "token_len min/mean/median/max: "
        f"{min(lens) if lens else 0} / {(_safe_mean(lens)):.2f} / {st.median(lens) if lens else 0} / {max(lens) if lens else 0}"
    )
    total_tokens = len(flat)
    anom_tokens = token_counts.get(1, 0)
    out(
        "token_labels: "
        f"0={token_counts.get(0, 0)}, 1={anom_tokens}, total={total_tokens}, anom_ratio={_format_ratio(anom_tokens / total_tokens) if total_tokens else '0.00%'}"
    )
    total_sents = len(sent_y)
    anom_sents = sent_counts.get(1, 0)
    out(
        "sentence_labels: "
        f"0={sent_counts.get(0, 0)}, 1={anom_sents}, total={total_sents}, anom_ratio={_format_ratio(anom_sents / total_sents) if total_sents else '0.00%'}"
    )
    return {
        "tokens": tokens,
        "labels": labels,
        "sentences": data.get("sentences", None),
        "sent_y": sent_y,
        "stats": {
            "n_sentences": len(tokens),
            "token_len_min": min(lens) if lens else 0,
            "token_len_mean": _safe_mean(lens),
            "token_len_median": st.median(lens) if lens else 0,
            "token_len_max": max(lens) if lens else 0,
            "n_tokens_total": total_tokens,
            "n_tokens_anom": anom_tokens,
            "token_anom_ratio": (anom_tokens / total_tokens) if total_tokens else 0.0,
            "n_sent_anom": anom_sents,
            "sent_anom_ratio": (anom_sents / total_sents) if total_sents else 0.0,
        },
    }
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
def _try_write_xlsx(xlsx_path: str, stats_row: Dict[str, Any], sample_rows: List[Dict[str, Any]]):
    try:
        import pandas as pd
    except Exception as e:
        raise RuntimeError(
            "XLSX export requires pandas (and typically openpyxl). "
            "Install: pip install pandas openpyxl"
        ) from e
    with pd.ExcelWriter(xlsx_path) as writer:
        pd.DataFrame([stats_row]).to_excel(writer, index=False, sheet_name="stats")
        pd.DataFrame(sample_rows).to_excel(writer, index=False, sheet_name="samples")
def sample_indices(sent_y, n_total: int, n_anom: int, seed: int):
    rng = np.random.default_rng(seed)
    normal_idx = [i for i, y in enumerate(sent_y) if int(y) == 0]
    anom_idx = [i for i, y in enumerate(sent_y) if int(y) == 1]
    n_anom = min(n_anom, len(anom_idx))
    n_norm = max(0, n_total - n_anom)
    n_norm = min(n_norm, len(normal_idx))
    picked = []
    if n_anom:
        picked.extend(rng.choice(anom_idx, size=n_anom, replace=False).tolist())
    if n_norm:
        picked.extend(rng.choice(normal_idx, size=n_norm, replace=False).tolist())
    rng.shuffle(picked)
    return picked
def main():
    parser = argparse.ArgumentParser(
        description="Inspect TokenCore datasets (*.npy). Prints formatted samples and basic stats."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Dataset to inspect: all | restaurant_review | sms_spam | grammar",
    )
    parser.add_argument("--n", type=int, default=20, help="Total examples to print per dataset")
    parser.add_argument(
        "--n_anom",
        type=int,
        default=7,
        help="How many anomalous examples to try to include per dataset (if available)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no_color",
        action="store_true",
        help="Disable ANSI colors (useful if your terminal doesn't render colors)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory for exported files (default: script directory)",
    )
    parser.add_argument(
        "--xlsx",
        action="store_true",
        help="Also export XLSX (requires pandas + openpyxl)",
    )
    parser.add_argument(
        "--no_write",
        action="store_true",
        help="Disable writing files; only print to console",
    )
    args = parser.parse_args()
    enable_color = not args.no_color
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(script_dir)
    if not args.no_write:
        _ensure_dir(out_dir)
    name_to_path = {
        "restaurant_review": os.path.join(script_dir, "restaurant_review.npy"),
        "sms_spam": os.path.join(script_dir, "sms_spam.npy"),
        "grammar": os.path.join(script_dir, "grammar.npy"),
    }
    if args.dataset == "all":
        targets = list(name_to_path.items())
    else:
        if args.dataset not in name_to_path:
            raise SystemExit(f"Unknown --dataset '{args.dataset}'.")
        targets = [(args.dataset, name_to_path[args.dataset])]
    for short_name, path in targets:
        if not os.path.exists(path):
            print(f"Missing file: {path}")
            continue
        data = np.load(path, allow_pickle=True).item()
        info = summarize_dataset(os.path.basename(path), data)
        tokens = info["tokens"]
        labels = info["labels"]
        sentences = info["sentences"]
        sent_y = info["sent_y"]
        stats = info["stats"]
        picked = sample_indices(sent_y, n_total=args.n, n_anom=args.n_anom, seed=args.seed)
        dataset_base = os.path.splitext(os.path.basename(path))[0]
        samples_csv_path = os.path.join(out_dir, f"{dataset_base}_samples.csv")
        stats_csv_path = os.path.join(out_dir, f"{dataset_base}_stats.csv")
        xlsx_path = os.path.join(out_dir, f"{dataset_base}_samples.xlsx")
        sample_rows = []
        for idx in picked:
            sentence = sentences[idx] if sentences is not None else None
            print_example(idx, sentence, tokens[idx], labels[idx], enable_color=enable_color)
            sent_label = 1 if any(int(x) == 1 for x in labels[idx]) else 0
            anomaly_pos = [i for i, y in enumerate(labels[idx]) if int(y) == 1]
            sample_rows.append(
                {
                    "Dataset": dataset_base,
                    "Sample Index": idx,
                    "Sentence Label (0=Normal, 1=Anomalous)": sent_label,
                    "Original Sentence": sentence if sentence is not None else "",
                    "Token Count": len(tokens[idx]),
                    "Inline Display (anomalous tokens in brackets)": render_inline(tokens[idx], labels[idx], enable_color=False),
                    "tokens(JSON)": json.dumps(tokens[idx], ensure_ascii=False),
                    "labels(JSON)": json.dumps([int(x) for x in labels[idx]], ensure_ascii=False),
                    "Anomaly Positions(JSON)": json.dumps(anomaly_pos, ensure_ascii=False),
                }
            )
        if args.no_write:
            continue
        with open(stats_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Dataset",
                    "Sentence Count",
                    "Token Length Min",
                    "Token Length Mean",
                    "Token Length Median",
                    "Token Length Max",
                    "Total Tokens",
                    "Anomalous Token Count",
                    "Anomalous Token Ratio",
                    "Anomalous Sentence Count",
                    "Anomalous Sentence Ratio",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "Dataset": dataset_base,
                    "Sentence Count": stats["n_sentences"],
                    "Token Length Min": stats["token_len_min"],
                    "Token Length Mean": f"{stats['token_len_mean']:.2f}",
                    "Token Length Median": stats["token_len_median"],
                    "Token Length Max": stats["token_len_max"],
                    "Total Tokens": stats["n_tokens_total"],
                    "Anomalous Token Count": stats["n_tokens_anom"],
                    "Anomalous Token Ratio": _format_ratio(stats["token_anom_ratio"]),
                    "Anomalous Sentence Count": stats["n_sent_anom"],
                    "Anomalous Sentence Ratio": _format_ratio(stats["sent_anom_ratio"]),
                }
            )
        with open(samples_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Dataset",
                    "Sample Index",
                    "Sentence Label (0=Normal, 1=Anomalous)",
                    "Original Sentence",
                    "Token Count",
                    "Inline Display (anomalous tokens in brackets)",
                    "tokens(JSON)",
                    "labels(JSON)",
                    "Anomaly Positions(JSON)",
                ],
            )
            writer.writeheader()
            writer.writerows(sample_rows)
        if args.xlsx:
            stats_row = {
                "Dataset": dataset_base,
                "Sentence Count": stats["n_sentences"],
                "Token Length Min": stats["token_len_min"],
                "Token Length Mean": stats["token_len_mean"],
                "Token Length Median": stats["token_len_median"],
                "Token Length Max": stats["token_len_max"],
                "Total Tokens": stats["n_tokens_total"],
                "Anomalous Token Count": stats["n_tokens_anom"],
                "Anomalous Token Ratio": _format_ratio(stats["token_anom_ratio"]),
                "Anomalous Sentence Count": stats["n_sent_anom"],
                "Anomalous Sentence Ratio": _format_ratio(stats["sent_anom_ratio"]),
            }
            _try_write_xlsx(xlsx_path, stats_row=stats_row, sample_rows=sample_rows)
if __name__ == "__main__":
    main()