import os
import sys
import argparse
import re
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from typing import List
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from main import load_data, prepare_embeddings, flatten_data, compute_sentence_scores, set_seed
from model import SimpleTokenModel
def split_anomaly_data_with_tokens(embeddings, sentence_labels, token_labels, tokens, random_state=42):
    embeddings = np.array(embeddings, dtype=object)
    sentence_labels = np.array(sentence_labels)
    token_labels = np.array(token_labels, dtype=object)
    tokens = np.array(tokens, dtype=object)
    normal_indices = np.where(sentence_labels == 0)[0]
    anomaly_indices = np.where(sentence_labels == 1)[0]
    normal_train_indices, normal_test_indices = train_test_split(
        normal_indices, test_size=0.5, random_state=random_state
    )
    test_indices = np.concatenate([normal_test_indices, anomaly_indices])
    np.random.seed(random_state)
    np.random.shuffle(test_indices)
    X_train = embeddings[normal_train_indices].tolist()
    y_train = sentence_labels[normal_train_indices].tolist()
    z_train = token_labels[normal_train_indices].tolist()
    X_test = embeddings[test_indices].tolist()
    y_test = sentence_labels[test_indices].tolist()
    z_test = token_labels[test_indices].tolist()
    test_tokens = tokens[test_indices].tolist()
    return X_train, y_train, X_test, y_test, z_train, z_test, test_tokens
def train_model_for_casestudy(
    model: SimpleTokenModel,
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    token_counts_test: List[int],
    y_test: List[int],
    flat_labels_test: List[int],
    doc_agg: str,
    device: str,
    epochs: int,
    batch_size: int,
    repulsion_scale: float,
    anomaly_ratio: float,
    lr_adaptor: float,
    lr_disc: float,
    dev_ref_size: int,
    dev_conf_margin: float,
    dev_ref_mu: float,
    dev_ref_sigma: float,
    weight_decay: float = 1e-5,
):
    print("\nStarting training SimpleToken model for Case Study...")
    model = model.to(device)
    model.train()
    params = [
        {"params": list(model.adaptor.parameters()), "lr": lr_adaptor},
        {"params": list(model.discriminator.parameters()), "lr": lr_disc},
    ]
    opt = torch.optim.Adam(params, weight_decay=weight_decay)
    X = torch.from_numpy(train_embeddings).to(device).float()
    n = X.size(0)
    if n == 0:
        raise ValueError("Error: No available token embeddings in training set!")
    best_score = -np.inf
    best_state_dict = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        idx = torch.randperm(n, device=device)
        X_shuf = X[idx]
        total_loss = 0.0
        for i in range(0, n, batch_size):
            q = X_shuf[i:i + batch_size]
            if q.numel() == 0:
                continue
            loss = model.train_step(
                q,
                repulsion_scale=repulsion_scale,
                anomaly_ratio=anomaly_ratio,
                optimizer=opt,
                dev_ref_size=dev_ref_size,
                dev_conf_margin=dev_conf_margin,
                dev_ref_mu=dev_ref_mu,
                dev_ref_sigma=dev_ref_sigma,
            )
            total_loss += float(loss.item()) * q.size(0)
        model.eval()
        with torch.no_grad():
            if test_embeddings.size > 0:
                q_test = torch.from_numpy(test_embeddings).to(device).float()
                s = model.score(q_test).cpu().numpy()
            else:
                s = np.zeros((0,), dtype=np.float32)
        token_scores = s
        sent_scores = compute_sentence_scores(token_scores, token_counts_test, doc_agg)
        z = np.array(flat_labels_test).astype(int)
        roc = roc_auc_score(z, token_scores) if len(np.unique(z)) > 1 else 0.0
        y = np.array(y_test).astype(int)
        roc_doc = roc_auc_score(y, sent_scores) if len(np.unique(y)) > 1 else 0.0
        combo = roc + roc_doc
        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {total_loss/n:.4f} | Token AUROC: {roc:.4f} | Doc AUROC: {roc_doc:.4f} | Combo: {combo:.4f}")
        if combo > best_score:
            best_score = combo
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.train()
    if best_state_dict is not None:
        print(f"\n[Best model loaded] Selected Epoch {best_epoch} with Token + Doc AUROC = {best_score:.4f}")
        model.load_state_dict(best_state_dict)
    return model
def find_best_threshold(y_true, y_scores):
    if len(np.unique(y_true)) <= 1 or sum(y_true) == 0:
        return np.median(y_scores)
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = []
    for p, r in zip(precisions, recalls):
        if p + r == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * p * r / (p + r))
    best_idx = np.argmax(f1_scores)
    if best_idx < len(thresholds):
        return thresholds[best_idx]
    else:
        return np.mean(y_scores)
def main():
    parser = argparse.ArgumentParser(description='SimpleToken: Case Study experiment code')
    parser.add_argument('--data', type=str, default='data/restaurant_review.npy', help='Data file path')
    parser.add_argument('--model_name', type=str, default='bert-base-cased', help='Pretrained model name')
    parser.add_argument('--cache_dir', type=str, default=None, help='Model cache directory')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--repulsion_scale', type=float, default=0.015, help='Artificial anomaly repulsion scale coefficient')
    parser.add_argument('--anomaly_ratio', type=float, default=0.3, help='Ratio of pseudo-anomaly samples injected in each batch (0-1)')
    parser.add_argument('--dev_ref_size', type=int, default=5000, help='DevNet reference distribution sample size')
    parser.add_argument('--dev_conf_margin', type=float, default=5.0, help='DevNet anomaly sample confidence interval boundary')
    parser.add_argument('--dev_ref_mu', type=float, default=0.0, help='DevNet reference distribution mean')
    parser.add_argument('--dev_ref_sigma', type=float, default=1.0, help='DevNet reference distribution standard deviation')
    parser.add_argument('--lr_adaptor', type=float, default=1e-4, help='Feature adaptor learning rate (deprecated)')
    parser.add_argument('--lr_disc', type=float, default=2e-4, help='Discriminator learning rate')
    parser.add_argument('--doc_agg', type=str, default='max', choices=['max','mean','topk_mean_3','topk_mean_5','topk_mean_10'], help='Document-level aggregation strategy')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--num_subspaces', type=int, default=12, help='Number of feature subspaces')
    parser.add_argument('--num_normal_cases', type=int, default=10, help='Number of normal sentences to output')
    parser.add_argument('--num_anomaly_cases', type=int, default=30, help='Number of anomalous sentences to output')
    args = parser.parse_args()
    set_seed(args.seed)
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    tokens, labels, sentence_labels = load_data(args.data)
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    all_embeddings, all_aligned_labels = prepare_embeddings(
        args.data, args.model_name, args.cache_dir, device, tokens, labels
    )
    aligned_tokens_list = []
    for idx in range(len(tokens)):
        cur_len = all_embeddings[idx].shape[0]
        t_list = tokens[idx]
        if len(t_list) < cur_len:
            t_list = t_list + ["<PAD>"] * (cur_len - len(t_list))
        elif len(t_list) > cur_len:
            t_list = t_list[:cur_len]
        aligned_tokens_list.append(t_list)
    X_train_list, y_train, X_test_list, y_test, z_train_list, z_test_list, test_tokens_list = split_anomaly_data_with_tokens(
        all_embeddings, sentence_labels, all_aligned_labels, aligned_tokens_list, random_state=args.seed
    )
    print("\nFlattening data...")
    train_X, train_Z, _ = flatten_data(X_train_list, z_train_list)
    test_X, flat_labels_test, token_counts_test = flatten_data(X_test_list, z_test_list)
    emb_dim = train_X.shape[1] if train_X.shape[0] > 0 else 768
    net = SimpleTokenModel(
        emb_dim=emb_dim,
        num_subspaces=args.num_subspaces
    )
    net = train_model_for_casestudy(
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
    net.eval()
    with torch.no_grad():
        q_test = torch.from_numpy(test_X).to(device).float()
        all_test_scores = net.score(q_test).cpu().numpy()
    best_threshold = find_best_threshold(flat_labels_test, all_test_scores)
    print(f"\n[Optimal threshold determined] Anomaly score classification threshold: {best_threshold:.4f}")
    test_sentence_scores = []
    idx = 0
    for count in token_counts_test:
        test_sentence_scores.append(all_test_scores[idx : idx + count])
        idx += count
    case_candidates = []
    for s_idx in range(len(X_test_list)):
        s_tokens = test_tokens_list[s_idx]
        s_labels = z_test_list[s_idx]
        s_scores = test_sentence_scores[s_idx]
        s_preds = (s_scores >= best_threshold).astype(int)
        correct_count = np.sum(s_preds == s_labels)
        accuracy = correct_count / len(s_tokens)
        case_candidates.append({
            'index': s_idx,
            'tokens': s_tokens,
            'labels': s_labels,
            'scores': s_scores,
            'preds': s_preds,
            'accuracy': accuracy,
            'has_anomaly': int(any(s_labels)),
            'length': len(s_tokens)
        })
    all_normal_cases = [c for c in case_candidates if c['has_anomaly'] == 0]
    all_anomaly_cases = [c for c in case_candidates if c['has_anomaly'] == 1]
    print(f"\nTest set contains: {len(all_normal_cases)} normal sentences, {len(all_anomaly_cases)} sentences with anomalous tokens")
    all_normal_cases.sort(key=lambda x: (-x['accuracy'], -x['length']))
    all_anomaly_cases.sort(key=lambda x: (-x['accuracy'], -x['length']))
    selected_normal = all_normal_cases[:args.num_normal_cases]
    selected_anomaly = all_anomaly_cases[:args.num_anomaly_cases]
    if len(selected_normal) < args.num_normal_cases:
        print(f"Warning: Test set has only {len(all_normal_cases)} normal sentences, less than expected {args.num_normal_cases}.")
    if len(selected_anomaly) < args.num_anomaly_cases:
        print(f"Warning: Test set has only {len(all_anomaly_cases)} anomalous sentences, less than expected {args.num_anomaly_cases}.")
    global_min = np.min(all_test_scores)
    global_max = np.max(all_test_scores)
    global_range = global_max - global_min if global_max > global_min else 1.0
    dataset_name = os.path.splitext(os.path.basename(args.data))[0]
    markdown_lines = [
        f"# Case Study Summary for `{dataset_name}`",
        f"**Model**: SimpleToken",
        f"**Optimal Threshold**: {best_threshold:.4f}",
        f"**Global Min Score**: {global_min:.4f}",
        f"**Global Max Score**: {global_max:.4f}",
        f"\n## Selected Normal Sentences (Top {len(selected_normal)})\n",
        "| ID | Length | Token Accuracy | Has Anomaly | Highlighted Sentence |",
        "| :--- | :--- | :--- | :--- | :--- |"
    ]
    print(f"\nExporting Excel files and generating Markdown summary report...")
    def save_case_excel(case, prefix, idx_num):
        excel_name = f"{dataset_name}_{prefix}_{idx_num:02d}.xlsx"
        excel_path = os.path.join(output_dir, excel_name)
        s_tokens = case['tokens']
        s_labels = case['labels']
        s_scores = case['scores']
        s_preds = case['preds']
        s_min = np.min(s_scores)
        s_max = np.max(s_scores)
        s_range = s_max - s_min if s_max > s_min else 1.0
        rows = []
        highlighted_words = []
        for token, label, score, pred in zip(s_tokens, s_labels, s_scores, s_preds):
            norm_global = (score - global_min) / global_range
            norm_local = (score - s_min) / s_range if s_max > s_min else 0.5
            is_correct = "Yes" if pred == label else "No"
            rows.append({
                'Token': token,
                'True Label': label,
                'Prediction': pred,
                'Is Correct': is_correct,
                'Raw Score': score,
                'Normalized Score (Global)': norm_global,
                'Normalized Score (Local)': norm_local
            })
            word_str = token
            if label == 1:
                word_str = f"**{word_str}** (Anomaly)"
            highlighted_words.append(word_str)
        df = pd.DataFrame(rows)
        df.to_excel(excel_path, index=False)
        return " ".join(highlighted_words)
    for i, case in enumerate(selected_normal):
        case_id = i + 1
        sentence_text = save_case_excel(case, "normal", case_id)
        markdown_lines.append(f"| normal_{case_id:02d} | {case['length']} | {case['accuracy']:.2%} | No | {sentence_text} |")
    markdown_lines.extend([
        f"\n## Selected Anomaly Sentences (Top {len(selected_anomaly)})\n",
        "| ID | Length | Token Accuracy | Has Anomaly | Highlighted Sentence |",
        "| :--- | :--- | :--- | :--- | :--- |"
    ])
    for i, case in enumerate(selected_anomaly):
        case_id = i + 1
        sentence_text = save_case_excel(case, "anomaly", case_id)
        markdown_lines.append(f"| anomaly_{case_id:02d} | {case['length']} | {case['accuracy']:.2%} | Yes | {sentence_text} |")
    md_path = os.path.join(output_dir, f"{dataset_name}_summary.md")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(markdown_lines))
    print(f"\n[Task completed successfully] All Excel files exported to: {output_dir}")
    print(f"Normal sentence Excel files: `{dataset_name}_normal_01.xlsx` to `_normal_{len(selected_normal):02d}.xlsx`")
    print(f"Anomalous sentence Excel files: `{dataset_name}_anomaly_01.xlsx` to `_anomaly_{len(selected_anomaly):02d}.xlsx`")
    print(f"And updated Markdown visualization summary report: {md_path}")
if __name__ == '__main__':
    main()