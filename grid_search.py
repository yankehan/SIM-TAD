import argparse
import itertools
import os
import re
import subprocess
import sys
from datetime import datetime
from typing import List, Optional
try:
    import pandas as pd
except ImportError as exc:
    raise ImportError(
        "Grid search requires pandas. Please install it via 'pip install pandas openpyxl'."
    ) from exc
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPULSION_SCALES = [0.1, 0.3, 0.5, 0.7]
DEFAULT_ANOMALY_RATIOS = [0.1, 0.3, 0.5, 0.7]
DEFAULT_LR_DISCS = [1e-3, 1e-4, 1e-5]
DEFAULT_DEV_CONF_MARGINS = [1.0, 0.5, 0.2, 0.1]
DEFAULT_SEEDS = [41, 42, 43]
LEGACY_UNSUPPORTED_MAIN_ARGS = {"--metrics_out"}
def _parse_float_list(text: Optional[str], default: List[float]) -> List[float]:
    if text is None:
        return default
    values: List[float] = []
    for part in re.split(r"[，,\s]+", text.strip()):
        if part:
            values.append(float(part))
    return values if values else default
def _parse_int_list(text: Optional[str], default: List[int]) -> List[int]:
    if text is None:
        return default
    values: List[int] = []
    for part in re.split(r"[，,\s]+", text.strip()):
        if part:
            values.append(int(part))
    return values if values else default
def _sanitize_main_command(cmd: List[str]) -> List[str]:
    sanitized: List[str] = []
    i = 0
    while i < len(cmd):
        token = cmd[i]
        if token in LEGACY_UNSUPPORTED_MAIN_ARGS:
            i += 1
            if i < len(cmd) and not cmd[i].startswith("--"):
                i += 1
            continue
        sanitized.append(token)
        i += 1
    return sanitized
def _dataset_tag(data_path: str) -> str:
    base = os.path.splitext(os.path.basename(data_path))[0]
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return tag or "dataset"
def build_command(args, combo_params, seeds):
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "main.py"),
        "--data",
        args.data,
        "--seeds",
        ",".join(str(s) for s in seeds),
        "--repulsion_scale",
        str(combo_params["repulsion_scale"]),
        "--anomaly_ratio",
        str(combo_params["anomaly_ratio"]),
        "--lr_disc",
        str(combo_params["lr_disc"]),
    ]
    if args.model_name:
        cmd += ["--model_name", args.model_name]
    if args.cache_dir:
        cmd += ["--cache_dir", args.cache_dir]
    if args.device:
        cmd += ["--device", args.device]
    if args.doc_agg:
        cmd += ["--doc_agg", args.doc_agg]
    if args.batch_size:
        cmd += ["--batch_size", str(args.batch_size)]
    if args.num_subspaces is not None:
        cmd += ["--num_subspaces", str(args.num_subspaces)]
    if args.epochs:
        cmd += ["--epochs", str(args.epochs)]
    if args.lr_adaptor:
        cmd += ["--lr_adaptor", str(args.lr_adaptor)]
    if args.dev_ref_size is not None:
        cmd += ["--dev_ref_size", str(args.dev_ref_size)]
    dev_conf_margin = combo_params.get("dev_conf_margin", args.dev_conf_margin)
    if dev_conf_margin is not None:
        cmd += ["--dev_conf_margin", str(dev_conf_margin)]
    if args.dev_ref_mu is not None:
        cmd += ["--dev_ref_mu", str(args.dev_ref_mu)]
    if args.dev_ref_sigma is not None:
        cmd += ["--dev_ref_sigma", str(args.dev_ref_sigma)]
    return _sanitize_main_command(cmd)
SUMMARY_TOKEN_PATTERN = re.compile(
    r"\[Token-level\]\s+ROC-AUC:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*PR-AUC:\s*([0-9.]+)\s*±\s*([0-9.]+)"
)
SUMMARY_DOC_PATTERN = re.compile(
    r"\[Doc-level\s+\]\s+ROC-AUC:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*PR-AUC:\s*([0-9.]+)\s*±\s*([0-9.]+)"
)
SUMMARY_SUM_PATTERN = re.compile(r"Sum\(ROC-AUC\):\s*([0-9.]+)\s*±\s*([0-9.]+)")
SUMMARY_HEADER_PATTERN = re.compile(r"===\s*Multi-seed results summary(?:\((.+?)\))?\s*===")
def _normalize_epoch_label(summary_title: Optional[str]) -> str:
    if not summary_title:
        return "epoch-best"
    if "best" in summary_title or "last" in summary_title:
        return "epoch-best"
    m = re.search(r"epoch\s*(\d+)", summary_title)
    if m:
        return f"epoch-{int(m.group(1))}"
    return summary_title.strip()
def parse_summary_from_log(log_path: str) -> Optional[List[dict]]:
    if not os.path.exists(log_path):
        return None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    summaries: List[dict] = []
    lines = content.splitlines()
    for i, line in enumerate(lines):
        h = SUMMARY_HEADER_PATTERN.search(line)
        if not h:
            continue
        summary_title = h.group(1) if h.group(1) else None
        token_match = None
        doc_match = None
        sum_match = None
        for j in range(i + 1, min(i + 12, len(lines))):
            if token_match is None:
                token_match = SUMMARY_TOKEN_PATTERN.search(lines[j])
            if doc_match is None:
                doc_match = SUMMARY_DOC_PATTERN.search(lines[j])
            if sum_match is None:
                sum_match = SUMMARY_SUM_PATTERN.search(lines[j])
            if token_match and doc_match and sum_match:
                break
        if not (token_match and doc_match and sum_match):
            continue
        try:
            token_vals = [float(token_match.group(k)) for k in range(1, 5)]
            doc_vals = [float(doc_match.group(k)) for k in range(1, 5)]
            sum_vals = [float(sum_match.group(k)) for k in range(1, 3)]
        except (ValueError, TypeError):
            continue
        summaries.append(
            {
                "epoch": _normalize_epoch_label(summary_title),
                "summary_title": summary_title,
                "token_roc_auc_mean": token_vals[0],
                "token_roc_auc_std": token_vals[1],
                "token_pr_auc_mean": token_vals[2],
                "token_pr_auc_std": token_vals[3],
                "doc_roc_auc_mean": doc_vals[0],
                "doc_roc_auc_std": doc_vals[1],
                "doc_pr_auc_mean": doc_vals[2],
                "doc_pr_auc_std": doc_vals[3],
                "sum_roc_mean": sum_vals[0],
                "sum_roc_std": sum_vals[1],
            }
        )
    if summaries:
        return summaries
    token_match = SUMMARY_TOKEN_PATTERN.search(content)
    doc_match = SUMMARY_DOC_PATTERN.search(content)
    sum_match = SUMMARY_SUM_PATTERN.search(content)
    if not (token_match and doc_match and sum_match):
        return None
    try:
        token_vals = [float(token_match.group(i)) for i in range(1, 5)]
        doc_vals = [float(doc_match.group(i)) for i in range(1, 5)]
        sum_vals = [float(sum_match.group(i)) for i in range(1, 3)]
    except (ValueError, TypeError):
        return None
    return [
        {
            "epoch": "epoch-best",
            "summary_title": None,
            "token_roc_auc_mean": token_vals[0],
            "token_roc_auc_std": token_vals[1],
            "token_pr_auc_mean": token_vals[2],
            "token_pr_auc_std": token_vals[3],
            "doc_roc_auc_mean": doc_vals[0],
            "doc_roc_auc_std": doc_vals[1],
            "doc_pr_auc_mean": doc_vals[2],
            "doc_pr_auc_std": doc_vals[3],
            "sum_roc_mean": sum_vals[0],
            "sum_roc_std": sum_vals[1],
        }
    ]
def run_combo(args, combo_id, combo_params, seeds):
    combo_dir = os.path.join(args.output_dir, combo_id)
    log_path = os.path.join(combo_dir, "train.log")
    os.makedirs(combo_dir, exist_ok=True)
    cmd = build_command(args, combo_params, seeds)
    status = "ok"
    message = ""
    start_time = datetime.now()
    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write("Command: %s\n" % " ".join(cmd))
        log_f.write(f"Started at: {start_time.isoformat()}\n")
        log_f.flush()
        try:
            subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, check=True, cwd=SCRIPT_DIR)
        except subprocess.CalledProcessError as exc:
            status = "failed"
            message = f"Exit code {exc.returncode}"
        except Exception as exc:
            status = "failed"
            message = f"Unexpected error: {exc}"
    summaries = None
    if status == "ok":
        summaries = parse_summary_from_log(log_path)
        if summaries is None or len(summaries) == 0:
            status = "failed"
            message = "Failed to parse metrics from log, please check log"
    end_time = datetime.now()
    rows: List[dict] = []
    if status != "ok":
        rows.append(
            {
                "combo_id": combo_id,
                "data": args.data,
                "repulsion_scale": combo_params["repulsion_scale"],
                "anomaly_ratio": combo_params["anomaly_ratio"],
                "lr_disc": combo_params["lr_disc"],
                "dev_conf_margin": combo_params.get("dev_conf_margin"),
                "epoch": "epoch-best",
                "duration_sec": (end_time - start_time).total_seconds(),
                "token_roc_auc_mean": None,
                "token_roc_auc_std": None,
                "token_pr_auc_mean": None,
                "token_pr_auc_std": None,
                "doc_roc_auc_mean": None,
                "doc_roc_auc_std": None,
                "doc_pr_auc_mean": None,
                "doc_pr_auc_std": None,
                "sum_roc_mean": None,
            }
        )
        return rows
    for summary in summaries:
        rows.append(
            {
                "combo_id": combo_id,
                "data": args.data,
                "repulsion_scale": combo_params["repulsion_scale"],
                "anomaly_ratio": combo_params["anomaly_ratio"],
                "lr_disc": combo_params["lr_disc"],
                "dev_conf_margin": combo_params.get("dev_conf_margin"),
                "epoch": summary.get("epoch"),
                "duration_sec": (end_time - start_time).total_seconds(),
                "token_roc_auc_mean": summary.get("token_roc_auc_mean"),
                "token_roc_auc_std": summary.get("token_roc_auc_std"),
                "token_pr_auc_mean": summary.get("token_pr_auc_mean"),
                "token_pr_auc_std": summary.get("token_pr_auc_std"),
                "doc_roc_auc_mean": summary.get("doc_roc_auc_mean"),
                "doc_roc_auc_std": summary.get("doc_roc_auc_std"),
                "doc_pr_auc_mean": summary.get("doc_pr_auc_mean"),
                "doc_pr_auc_std": summary.get("doc_pr_auc_std"),
                "sum_roc_mean": summary.get("sum_roc_mean"),
            }
        )
    return rows
def write_excel(rows: List[dict], output_path: str):
    if not rows:
        raise RuntimeError("No grid search rows to write.")
    df = pd.DataFrame(rows)
    best_row = None
    best_score = float("-inf")
    epoch_best_rows = [r for r in rows if r.get("epoch") == "epoch-best"]
    candidate_rows = epoch_best_rows if len(epoch_best_rows) > 0 else rows
    for row in candidate_rows:
        if row.get("status") == "ok" and row.get("sum_roc_mean") is not None:
            score = row["sum_roc_mean"]
            if score > best_score:
                best_score = score
                best_row = row
    best_df = pd.DataFrame([best_row]) if best_row else pd.DataFrame(columns=df.columns)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="all_results", index=False)
        best_df.to_excel(writer, sheet_name="best_result", index=False)
def main():
    parser = argparse.ArgumentParser(description="Grid search for SimpleToken-KNN")
    parser.add_argument("--data", required=True, help="Data file path, same as main.py")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS), help="Multiple random seeds, comma-separated")
    parser.add_argument("--model_name", type=str, default=None, help="Pretrained model name passed to main.py")
    parser.add_argument("--cache_dir", type=str, default=None, help="Cache directory passed to main.py")
    parser.add_argument("--device", type=str, default=None, help="cuda/cpu")
    parser.add_argument("--doc_agg", type=str, default=None, help="Document-level aggregation strategy")
    parser.add_argument("--batch_size", type=int, required=True, help="batch_size passed to main.py")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr_adaptor", type=float, default=1e-4, help="Feature adaptor learning rate")
    parser.add_argument("--num_subspaces", type=int, required=True, help="num_subspaces passed to main.py")
    parser.add_argument("--dev_ref_size", type=int, default=5000, help="DevNet reference distribution sample size")
    parser.add_argument("--dev_conf_margin", type=float, default=5.0, help="DevNet anomaly sample confidence interval boundary")
    parser.add_argument("--dev_ref_mu", type=float, default=0.0, help="DevNet reference distribution mean")
    parser.add_argument("--dev_ref_sigma", type=float, default=1.0, help="DevNet reference distribution standard deviation")
    parser.add_argument("--repulsion_scales", type=str, default=",".join(str(x) for x in DEFAULT_REPULSION_SCALES), help="Candidate repulsion_scale list")
    parser.add_argument("--anomaly_ratios", type=str, default=",".join(str(x) for x in DEFAULT_ANOMALY_RATIOS), help="Candidate anomaly_ratio list")
    parser.add_argument("--lr_discs", type=str, default=",".join(str(x) for x in DEFAULT_LR_DISCS), help="Candidate lr_disc list")
    parser.add_argument("--output_dir", type=str, default=os.path.join(SCRIPT_DIR, "grid_runs"), help="Log/metrics output directory for each combination")
    parser.add_argument("--excel_out", type=str, default=None, help="Final Excel output path (default under output_dir)")
    args = parser.parse_args()
    seeds = _parse_int_list(args.seeds, DEFAULT_SEEDS)
    repulsion_scales = _parse_float_list(args.repulsion_scales, DEFAULT_REPULSION_SCALES)
    anomaly_ratios = _parse_float_list(args.anomaly_ratios, DEFAULT_ANOMALY_RATIOS)
    lr_discs = _parse_float_list(args.lr_discs, DEFAULT_LR_DISCS)
    dev_conf_margins = list(DEFAULT_DEV_CONF_MARGINS)
    print(f"Using unified dev_conf_margin search range: {dev_conf_margins}")
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    combos = list(itertools.product(lr_discs, repulsion_scales, anomaly_ratios, dev_conf_margins))
    print(f"About to run {len(combos)} hyperparameter combinations, each containing {len(seeds)} seeds")
    excel_out = args.excel_out or os.path.join(
        args.output_dir,
        f"grid_search_results_{_dataset_tag(args.data)}.xlsx",
    )
    for idx, (ld, rs, ar, dcm) in enumerate(combos, start=1):
        combo_id = f"combo_{idx:03d}"
        print(f"\n[{combo_id}] repulsion_scale={rs}, anomaly_ratio={ar}, lr_disc={ld}, dev_conf_margin={dcm}")
        combo_params = {
            "repulsion_scale": rs,
            "anomaly_ratio": ar,
            "lr_disc": ld,
            "dev_conf_margin": dcm,
        }
        combo_rows = run_combo(args, combo_id, combo_params, seeds)
        rows.extend(combo_rows)
        if len(combo_rows) == 0:
            print(f"[{combo_id}] status=failed sum_roc_mean=None")
            print(f"[{combo_id}] message=No writable results produced")
            write_excel(rows, excel_out)
            print(f"[{combo_id}] Results updated to: {excel_out}")
            continue
        preferred_row = None
        for r in combo_rows:
            if r.get("epoch") == "epoch-best":
                preferred_row = r
                break
        if preferred_row is None:
            preferred_row = combo_rows[0]
        score = preferred_row.get("sum_roc_mean")
        print(f"[{combo_id}] epoch={preferred_row.get('epoch')} sum_roc_mean={score}")
        if score is not None:
            print(
                f"[{combo_id}] [Token-level] AUROC={preferred_row.get('token_roc_auc_mean')} PRAUC={preferred_row.get('token_pr_auc_mean')}"
            )
            print(
                f"[{combo_id}] [Doc-level  ] AUROC={preferred_row.get('doc_roc_auc_mean')} PRAUC={preferred_row.get('doc_pr_auc_mean')}"
            )
        write_excel(rows, excel_out)
        print(f"[{combo_id}] save in : {excel_out}")
    print(f"\nGrid search completed, results written to: {excel_out}")
if __name__ == "__main__":
    main()