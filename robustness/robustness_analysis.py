import argparse
import re
import sys
from pathlib import Path
from typing import List
import numpy as np
import torch
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from main import (
    SimpleTokenModel,
    flatten_data,
    load_data,
    prepare_embeddings,
    print_seed_summary,
    set_seed,
    split_data,
    train,
)
def parse_float_list(value: str) -> List[float]:
    values = [float(x) for x in re.split(r"[，,\s]+", value.strip()) if x != ""]
    for item in values:
        if item < 0.0 or item > 1.0:
            raise ValueError(f"Pollution ratio must be in [0, 1], current value: {item}")
    return values
def parse_int_list(value: str) -> List[int]:
    return [int(x) for x in re.split(r"[，,\s]+", value.strip()) if x != ""]
def compute_embedding_std(embeddings_list: List[np.ndarray]) -> float:
    valid_embeddings = [
        np.asarray(emb, dtype=np.float32)
        for emb in embeddings_list
        if np.asarray(emb).size > 0
    ]
    if len(valid_embeddings) == 0:
        return 0.0
    all_tokens = np.concatenate(valid_embeddings, axis=0)
    return float(np.std(all_tokens))
def contaminate_train_embeddings(
    train_embeddings: np.ndarray,
    pollution_ratio: float,
    embedding_std: float,
    seed: int,
) -> tuple[np.ndarray, int]:
    polluted_embeddings = train_embeddings.copy()
    token_count = polluted_embeddings.shape[0]
    if token_count == 0 or pollution_ratio <= 0.0 or embedding_std <= 0.0:
        return polluted_embeddings, 0
    polluted_count = min(token_count, max(1, int(round(token_count * pollution_ratio))))
    rng = np.random.default_rng(seed)
    polluted_indices = rng.choice(token_count, size=polluted_count, replace=False)
    noise = rng.normal(
        loc=0.0,
        scale=3.0 * embedding_std,
        size=polluted_embeddings[polluted_indices].shape,
    ).astype(polluted_embeddings.dtype, copy=False)
    polluted_embeddings[polluted_indices] += noise
    return polluted_embeddings, polluted_count
def main():
    parser = argparse.ArgumentParser(description="SimpleToken token embedding robustness experiment")
    parser.add_argument("--data", type=str, default="data/restaurant_review.npy", help="Data file path")
    parser.add_argument("--model_name", type=str, default="bert-base-cased", help="Pretrained model name")
    parser.add_argument("--cache_dir", type=str, default=None, help="Model cache directory")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--batch_size", type=int, required=True, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--repulsion_scale", type=float, default=0.015, help="Artificial anomaly repulsion scale coefficient")
    parser.add_argument("--anomaly_ratio", type=float, default=0.3, help="Ratio of pseudo-anomaly samples injected in each batch (0-1)")
    parser.add_argument("--dev_ref_size", type=int, default=5000, help="DevNet reference distribution sample size")
    parser.add_argument("--dev_conf_margin", type=float, default=5.0, help="DevNet anomaly sample confidence interval boundary")
    parser.add_argument("--dev_ref_mu", type=float, default=0.0, help="DevNet reference distribution mean")
    parser.add_argument("--dev_ref_sigma", type=float, default=1.0, help="DevNet reference distribution standard deviation")
    parser.add_argument("--lr_adaptor", type=float, default=1e-4, help="Feature adaptor learning rate (deprecated)")
    parser.add_argument("--lr_disc", type=float, default=2e-4, help="Discriminator learning rate")
    parser.add_argument("--doc_agg", type=str, default="max", choices=["max", "mean", "topk_mean_3", "topk_mean_5", "topk_mean_10"], help="Document-level aggregation strategy")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--seeds", type=str, default=None, help="Multiple random seeds, comma-separated, e.g.: --seeds 42,43,44")
    parser.add_argument("--num_subspaces", type=int, default=12, help="Number of feature subspaces")
    parser.add_argument("--pollution_ratio", type=float, default=None, help="Single training set token pollution ratio p")
    parser.add_argument("--pollution_ratios", type=str, default="0,0.05,0.1,0.2", help="Multiple pollution ratios p, comma-separated")
    args = parser.parse_args()
    if args.seeds is not None:
        seeds = parse_int_list(args.seeds)
    else:
        seeds = [args.seed]
    if args.pollution_ratio is not None:
        pollution_ratios = [args.pollution_ratio]
    else:
        pollution_ratios = parse_float_list(args.pollution_ratios)
    tokens, labels, sentence_labels = load_data(args.data)
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    all_embeddings, all_aligned_labels = prepare_embeddings(
        args.data, args.model_name, args.cache_dir, device, tokens, labels
    )
    embedding_std = compute_embedding_std(all_embeddings)
    print(f"\nFull token embedding standard deviation s (train+test): {embedding_std:.6f}")
    print(f"Pollution noise distribution: N(0, {3.0 * embedding_std:.6f})")
    final_summary_results = {}
    for pollution_ratio in pollution_ratios:
        token_rocs = []
        token_prs = []
        doc_rocs = []
        doc_prs = []
        epoch_metrics_by_seed = []
        print("\n" + "=" * 60)
        print(f"Starting robustness experiment: pollution ratio p={pollution_ratio}")
        print("=" * 60)
        for sd in seeds:
            set_seed(sd)
            X_train_list, _, X_test_list, y_test, z_train_list, z_test_list = split_data(
                all_embeddings, sentence_labels, all_aligned_labels, random_state=sd
            )
            print("\nFlattening training set data...")
            train_X, _, _ = flatten_data(X_train_list, z_train_list)
            train_X, polluted_count = contaminate_train_embeddings(
                train_X,
                pollution_ratio,
                embedding_std,
                seed=sd,
            )
            print(
                f"Training token embedding shape: {train_X.shape} | "
                f"Polluted token count: {polluted_count}/{train_X.shape[0]}"
            )
            print("Flattening test set data...")
            test_X, flat_labels_test, token_counts_test = flatten_data(X_test_list, z_test_list)
            if train_X.shape[0] > 0:
                emb_dim = train_X.shape[1]
            elif test_X.shape[0] > 0:
                emb_dim = test_X.shape[1]
            else:
                emb_dim = 768
            net = SimpleTokenModel(
                emb_dim=emb_dim,
                num_subspaces=args.num_subspaces,
            )
            _, best_metrics, _, epoch_metrics = train(
                net,
                train_X,
                test_X,
                token_counts_test,
                y_test,
                flat_labels_test,
                args.doc_agg,
                device,
                args.epochs,
                args.batch_size,
                args.repulsion_scale,
                args.anomaly_ratio,
                args.lr_adaptor,
                args.lr_disc,
                args.dev_ref_size,
                args.dev_conf_margin,
                args.dev_ref_mu,
                args.dev_ref_sigma,
            )
            if len(epoch_metrics) > 0:
                epoch_metrics_by_seed.append(epoch_metrics)
            if best_metrics is not None:
                token_rocs.append(float(best_metrics["token_roc_auc"]))
                token_prs.append(float(best_metrics["token_pr_auc"]))
                doc_rocs.append(float(best_metrics["doc_roc_auc"]))
                doc_prs.append(float(best_metrics["doc_pr_auc"]))
        if len(token_rocs) > 0:
            print_seed_summary(
                f"Robustness experiment p={pollution_ratio}, best epoch per seed",
                seeds,
                token_rocs,
                token_prs,
                doc_rocs,
                doc_prs,
            )
        if len(epoch_metrics_by_seed) > 0:
            common_epochs = min(len(hist) for hist in epoch_metrics_by_seed)
            for eidx in range(common_epochs):
                cur_token_rocs = [float(hist[eidx]["token_roc_auc"]) for hist in epoch_metrics_by_seed]
                cur_token_prs = [float(hist[eidx]["token_pr_auc"]) for hist in epoch_metrics_by_seed]
                cur_doc_rocs = [float(hist[eidx]["doc_roc_auc"]) for hist in epoch_metrics_by_seed]
                cur_doc_prs = [float(hist[eidx]["doc_pr_auc"]) for hist in epoch_metrics_by_seed]
                print_seed_summary(
                    f"Robustness experiment p={pollution_ratio}, epoch {eidx + 1}",
                    seeds,
                    cur_token_rocs,
                    cur_token_prs,
                    cur_doc_rocs,
                    cur_doc_prs,
                )
            last_idx = common_epochs - 1
            final_summary_results[pollution_ratio] = {
                "token_rocs": [float(hist[last_idx]["token_roc_auc"]) for hist in epoch_metrics_by_seed],
                "token_prs": [float(hist[last_idx]["token_pr_auc"]) for hist in epoch_metrics_by_seed],
                "doc_rocs": [float(hist[last_idx]["doc_roc_auc"]) for hist in epoch_metrics_by_seed],
                "doc_prs": [float(hist[last_idx]["doc_pr_auc"]) for hist in epoch_metrics_by_seed],
                "epoch_num": last_idx + 1
            }
    if final_summary_results:
        print("\n" + "*" * 70)
        print("Final experiment results summary (performance of last epoch under different pollution ratios)")
        print("*" * 70)
        for p, metrics in final_summary_results.items():
            print_seed_summary(
                f"[Summary] Robustness experiment p={p}, epoch {metrics['epoch_num']}",
                seeds,
                metrics["token_rocs"],
                metrics["token_prs"],
                metrics["doc_rocs"],
                metrics["doc_prs"],
            )
    print("\nMethod used: SimpleToken Robustness")
    print("Dataset processed:", args.data)
if __name__ == "__main__":
    main()