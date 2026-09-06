import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from main import build_bert, extract_embeddings_for_sentence, set_seed
def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot token vector similarity heatmap using the same BERT encoder as the main experiment"
    )
    parser.add_argument(
        "--sentence_a",
        type=str,
        default="I am a good student .",
        help="Sentence A (space-separated tokens)",
    )
    parser.add_argument(
        "--sentence_b",
        type=str,
        default="I is a studpid student .",
        help="Sentence B (space-separated tokens)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="bert-base-cased",
        help="Pretrained model name",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Huggingface cache directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda/cpu (default auto)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Output directory",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="intro_similarity_heatmap.pdf",
        help="Heatmap filename (recommended .pdf)",
    )
    parser.add_argument(
        "--csv_name",
        type=str,
        default="intro_token_similarity_matrix.csv",
        help="Similarity matrix csv filename",
    )
    return parser.parse_args()
def cosine_similarity_matrix(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-12)
    b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-12)
    return a_norm @ b_norm.T
def find_mismatch_positions(tokens_a: List[str], tokens_b: List[str]) -> Tuple[List[int], List[int], List[int]]:
    common_len = min(len(tokens_a), len(tokens_b))
    mismatch_on_diagonal = [i for i in range(common_len) if tokens_a[i] != tokens_b[i]]
    extra_a = list(range(common_len, len(tokens_a)))
    extra_b = list(range(common_len, len(tokens_b)))
    return mismatch_on_diagonal, extra_a, extra_b
def save_similarity_csv(csv_path: Path, sim: np.ndarray, row_tokens, col_tokens):
    with csv_path.open("w", encoding="utf-8-sig") as f:
        f.write("token_a/token_b," + ",".join(col_tokens) + "\n")
        for i, token in enumerate(row_tokens):
            vals = ",".join(f"{x:.6f}" for x in sim[i])
            f.write(f"{token},{vals}\n")
def plot_heatmap(sim: np.ndarray, row_tokens, col_tokens, mismatch_on_diagonal: List[int], output_path: Path):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"]
    })
    fig_w = 16
    fig_h = 8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    tick_fontsize = 31
    cell_fontsize = 28
    cbar_fontsize = 27
    sim_vis = np.clip(sim, 0.0, 1.0)
    im = ax.imshow(sim_vis, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_tokens)))
    ax.set_yticks(np.arange(len(row_tokens)))
    ax.set_xticklabels(col_tokens, fontsize=tick_fontsize)
    ax.set_yticklabels(row_tokens, fontsize=tick_fontsize)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    bold_words = {"am", "good", "is", "stupid", "studpid"}
    for label in ax.get_xticklabels():
        if label.get_text() in bold_words:
            label.set_fontweight("bold")
    for label in ax.get_yticklabels():
        if label.get_text() in bold_words:
            label.set_fontweight("bold")
    for i in range(sim.shape[0]):
        for j in range(sim.shape[1]):
            val = sim_vis[i, j]
            text_color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=cell_fontsize)
    for i in mismatch_on_diagonal:
        if i < sim.shape[0] and i < sim.shape[1]:
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#ff0000", linewidth=2.0))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=cbar_fontsize)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def main():
    args = parse_args()
    set_seed(args.seed)
    tokens_a = [x for x in args.sentence_a.strip().split(" ") if x]
    tokens_b = [x for x in args.sentence_b.strip().split(" ") if x]
    tokenizer, model, device = build_bert(args.model_name, args.cache_dir, args.device)
    emb_a = extract_embeddings_for_sentence(tokenizer, model, tokens_a, device).cpu().numpy()
    emb_b = extract_embeddings_for_sentence(tokenizer, model, tokens_b, device).cpu().numpy()
    sim = cosine_similarity_matrix(emb_a, emb_b)
    mismatch_on_diagonal, extra_a, extra_b = find_mismatch_positions(tokens_a, tokens_b)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = output_dir / args.output_name
    csv_path = output_dir / args.csv_name
    plot_heatmap(sim, tokens_a, tokens_b, mismatch_on_diagonal, heatmap_path)
    save_similarity_csv(csv_path, sim, tokens_a, tokens_b)
    print(f"Heatmap saved: {heatmap_path}")
    print(f"Similarity matrix saved: {csv_path}")
    if len(mismatch_on_diagonal) == 0 and len(extra_a) == 0 and len(extra_b) == 0:
        print("Two sentences have identical tokens at all positions, no red box drawn.")
    else:
        print("Token mismatch at positions (red boxes on diagonal):")
        for i in mismatch_on_diagonal:
            print(f"  pos={i}: '{tokens_a[i]}' vs '{tokens_b[i]}' | cos={sim[i, i]:.6f}")
        if len(extra_a) > 0:
            print(f"Sentence A is longer than B, extra token positions: {extra_a}")
        if len(extra_b) > 0:
            print(f"Sentence B is longer than A, extra token positions: {extra_b}")
if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()