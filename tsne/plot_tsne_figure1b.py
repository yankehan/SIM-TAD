import argparse
import inspect
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from main import flatten_data, load_data, prepare_embeddings, set_seed
DATASET_META = {
    "restaurant_review": {
        "file": "restaurant_review.npy",
        "title": "Review (Semantic Anomaly)",
    },
    "sms_spam": {
        "file": "sms_spam.npy",
        "title": "SMS_Spam (Text Corruption)",
    },
    "grammar": {
        "file": "grammar.npy",
        "title": "Grammar (Syntactic Anomaly)",
    },
}
def parse_args():
    parser = argparse.ArgumentParser(
        description="Figure1b-style token-level T-SNE visualization (3 datasets)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(PROJECT_ROOT / "data"),
        help="Data directory (containing *.npy files)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="restaurant_review,sms_spam,grammar",
        help="Datasets to plot, comma-separated",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="bert-base-cased",
        help="Pretrained model name for embedding extraction",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Huggingface model cache directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda/cpu (default auto)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--sample_size",
        type=int,
        default=4000,
        help="Total sampled tokens per dataset for T-SNE (hyperparameter)",
    )
    parser.add_argument(
        "--sample_anomaly_ratio",
        type=float,
        default=0.01,
        help="Target ratio of anomalous tokens in sampled set (default 0.375, corresponding to original 1500/4000)",
    )
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=0,
        help="PCA dimension before T-SNE (0 means no PCA)",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="T-SNE perplexity",
    )
    parser.add_argument(
        "--tsne_iter",
        type=int,
        default=1500,
        help="T-SNE iteration count",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs"),
        help="Output directory",
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="pdf",
        choices=["pdf", "png"],
        help="Output format (pdf or png)",
    )
    return parser.parse_args()
def parse_dataset_list(dataset_str: str):
    names = [x.strip() for x in dataset_str.split(",") if x.strip()]
    if not names:
        raise ValueError("--datasets cannot be empty")
    for name in names:
        if name not in DATASET_META:
            raise ValueError(f"Unsupported dataset: {name}, available: {list(DATASET_META.keys())}")
    return names
def stratified_token_sample(X: np.ndarray, y: np.ndarray, args):
    if args.sample_size <= 0:
        raise ValueError("--sample_size must be a positive integer")
    if len(X) <= args.sample_size:
        return X, y
    if not (0.0 <= args.sample_anomaly_ratio <= 1.0):
        raise ValueError("--sample_anomaly_ratio must be in [0, 1] range")
    rng = np.random.default_rng(args.seed)
    normal_idx = np.where(y == 0)[0]
    anomaly_idx = np.where(y == 1)[0]
    target_total = min(args.sample_size, len(y))
    target_anom = int(round(target_total * args.sample_anomaly_ratio))
    target_norm = target_total - target_anom
    n_anom = min(len(anomaly_idx), target_anom)
    n_norm = min(len(normal_idx), target_norm)
    shortfall = target_total - (n_norm + n_anom)
    if shortfall > 0:
        extra_norm = max(0, len(normal_idx) - n_norm)
        take_norm = min(shortfall, extra_norm)
        n_norm += take_norm
        shortfall -= take_norm
    if shortfall > 0:
        extra_anom = max(0, len(anomaly_idx) - n_anom)
        take_anom = min(shortfall, extra_anom)
        n_anom += take_anom
        shortfall -= take_anom
    picked = []
    if n_norm > 0:
        picked.extend(rng.choice(normal_idx, size=n_norm, replace=False).tolist())
    if n_anom > 0:
        picked.extend(rng.choice(anomaly_idx, size=n_anom, replace=False).tolist())
    if len(picked) < target_total:
        all_idx = np.arange(len(y))
        remain = np.setdiff1d(all_idx, np.array(picked, dtype=np.int64), assume_unique=False)
        need = min(target_total - len(picked), len(remain))
        if need > 0:
            picked.extend(rng.choice(remain, size=need, replace=False).tolist())
    picked = np.array(picked, dtype=np.int64)
    rng.shuffle(picked)
    return X[picked], y[picked]
def resolve_perplexity(base_perplexity: float, n_samples: int):
    if n_samples < 4:
        raise ValueError("Too few samples, at least 4 points needed for stable T-SNE")
    upper = (n_samples - 1) / 3.0
    lower = 2.0
    return float(max(lower, min(base_perplexity, upper)))
def build_tsne(tsne_iter: int, perplexity: float, seed: int):
    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "learning_rate": "auto",
        "init": "pca",
        "random_state": seed,
        "metric": "euclidean",
    }
    signature = inspect.signature(TSNE.__init__)
    if "max_iter" in signature.parameters:
        kwargs["max_iter"] = tsne_iter
    else:
        kwargs["n_iter"] = tsne_iter
    return TSNE(**kwargs)
def compute_tsne_embedding(X: np.ndarray, args):
    X_in = X
    if args.pca_dim and args.pca_dim > 0 and X.shape[1] > args.pca_dim and X.shape[0] > args.pca_dim:
        pca = PCA(n_components=args.pca_dim, random_state=args.seed)
        X_in = pca.fit_transform(X)
    perplexity = resolve_perplexity(args.perplexity, X_in.shape[0])
    tsne = build_tsne(args.tsne_iter, perplexity, args.seed)
    return tsne.fit_transform(X_in)
def get_dataset_xy(data_path: str, args):
    tokens, labels, _ = load_data(data_path)
    device = args.device if args.device else None
    embeddings_list, aligned_labels_list = prepare_embeddings(
        data_path=data_path,
        model_name=args.model_name,
        cache_dir=args.cache_dir,
        device=device,
        tokens=tokens,
        labels=labels,
    )
    X, z, _ = flatten_data(embeddings_list, aligned_labels_list)
    y = np.array(z, dtype=np.int64)
    X_s, y_s = stratified_token_sample(X, y, args)
    return X_s, y_s
def save_tsne_points(output_dir: Path, dataset: str, coords: np.ndarray, labels: np.ndarray):
    csv_path = output_dir / f"tsne_points_{dataset}.csv"
    arr = np.column_stack([coords, labels])
    np.savetxt(
        csv_path,
        arr,
        delimiter=",",
        header="x,y,label",
        comments="",
        fmt=["%.6f", "%.6f", "%d"],
    )
    return csv_path
def plot_all(results: list, output_dir: Path, output_format: str):
    color_normal = "#0000ff"
    color_anom = "#ff0000"
    for dataset, coords, labels in results:
        fig, ax = plt.subplots(figsize=(5, 5))
        normal_mask = labels == 0
        anom_mask = labels == 1
        ax.scatter(
            coords[normal_mask, 0],
            coords[normal_mask, 1],
            s=8,
            c=color_normal,
            alpha=0.55,
            linewidths=0,
        )
        ax.scatter(
            coords[anom_mask, 0],
            coords[anom_mask, 1],
            s=10,
            c=color_anom,
            alpha=0.75,
            linewidths=0,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#FFFFFF")
        ax.grid(False)
        output_path = output_dir / f"tsne_{dataset}.{output_format}"
        fig.savefig(output_path, format=output_format, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
def main():
    args = parse_args()
    set_seed(args.seed)
    dataset_names = parse_dataset_list(args.datasets)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    results = []
    for dataset in dataset_names:
        data_file = data_dir / DATASET_META[dataset]["file"]
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        print(f"\n=== Processing dataset: {dataset} ===")
        X, y = get_dataset_xy(str(data_file), args)
        print(f"Token count after sampling: {len(y)} | Anomalous token count: {int((y == 1).sum())}")
        coords = compute_tsne_embedding(X, args)
        csv_path = save_tsne_points(output_dir, dataset, coords, y)
        print(f"Scatter coordinates saved: {csv_path}")
        results.append((dataset, coords, y))
    plot_all(results, output_dir, args.output_format)
    print(f"\nT-SNE plots saved to: {output_dir}")
if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()