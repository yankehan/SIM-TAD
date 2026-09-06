import os
import argparse
import time
from typing import List
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModel
import sys
import re
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import SimpleTokenModel
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
def load_data(data_path: str):
    print(f"Loading local data: {data_path}")
    data = np.load(data_path, allow_pickle=True).item()
    tokens = data['tokens']
    labels = data['labels']
    sentence_labels = [1 if any(label_list) else 0 for label_list in labels]
    print("Data loading completed, statistics:")
    print(f"Total sentences: {len(tokens)} | Normal sentences: {len(tokens) - sum(sentence_labels)} | Anomalous sentences: {sum(sentence_labels)}")
    return tokens, labels, sentence_labels
def split_anomaly_data(embeddings, sentence_labels, token_labels, random_state=42):
    embeddings = np.array(embeddings, dtype=object)
    sentence_labels = np.array(sentence_labels)
    token_labels = np.array(token_labels, dtype=object)
    normal_indices = np.where(sentence_labels == 0)[0]
    anomaly_indices = np.where(sentence_labels == 1)[0]
    normal_train_indices, normal_test_indices = train_test_split(
        normal_indices, test_size=0.5, random_state=random_state
    )
    train_indices = normal_train_indices
    test_indices = np.concatenate([normal_test_indices, anomaly_indices])
    np.random.seed(random_state)
    np.random.shuffle(test_indices)
    X_train = embeddings[train_indices].tolist()
    y_train = sentence_labels[train_indices].tolist()
    z_train = token_labels[train_indices].tolist()
    X_test = embeddings[test_indices].tolist()
    y_test = sentence_labels[test_indices].tolist()
    z_test = token_labels[test_indices].tolist()
    return X_train, y_train, X_test, y_test, z_train, z_test
def split_data(embeddings, sentence_labels, labels, random_state=42):
    print("\nSplitting data according to TokenCore paper settings: Train 50% normal sentences, Test contains remaining 50% normal + all anomalies")
    X_train, y_train, X_test, y_test, z_train, z_test = split_anomaly_data(
        embeddings, sentence_labels, labels, random_state=random_state
    )
    print(f"Train set: {len(X_train)} sentences (normal) | Test set: {len(X_test)} sentences (normal+anomalous)")
    return X_train, y_train, X_test, y_test, z_train, z_test
def build_bert(model_name: str, cache_dir: str = None, device: str = None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return tokenizer, model, device
def aggregate_subwords_to_words(last_hidden_state: torch.Tensor, word_ids: List[int]) -> torch.Tensor:
    vectors = []
    current_positions = []
    prev_word = None
    for pos, widx in enumerate(word_ids):
        if widx is None:
            continue
        if widx != prev_word:
            if current_positions:
                sub_emb = last_hidden_state[0, current_positions, :]
                vectors.append(sub_emb.max(dim=0).values)
            current_positions = [pos]
            prev_word = widx
        else:
            current_positions.append(pos)
    if current_positions:
        sub_emb = last_hidden_state[0, current_positions, :]
        vectors.append(sub_emb.max(dim=0).values)
    if len(vectors) == 0:
        return torch.zeros(0, last_hidden_state.size(-1), device=last_hidden_state.device)
    return torch.stack(vectors, dim=0)
def extract_embeddings_for_sentence(tokenizer, model, tokens: List[str], device: str):
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors='pt',
        truncation=True,
        padding=False,
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
    word_ids = encoded.word_ids(batch_index=0)
    sent_emb = aggregate_subwords_to_words(last_hidden_state, word_ids)
    return sent_emb
def compute_all_embeddings_list(tokenizer, model, sentences: List[List[str]], labels: List[List[int]], device: str):
    all_emb_list = []
    all_lab_list = []
    print(f"Starting to extract embeddings for {len(sentences)} sentences...")
    for idx, (tokens, labs) in enumerate(zip(sentences, labels)):
        if idx % 500 == 0 and idx > 0:
            print(f"  Processed {idx}/{len(sentences)}")
        emb = extract_embeddings_for_sentence(tokenizer, model, tokens, device)
        emb_np = emb.cpu().numpy()
        all_emb_list.append(emb_np)
        cur_len = emb_np.shape[0]
        if len(labs) < cur_len:
            labs = labs + [0] * (cur_len - len(labs))
        elif len(labs) > cur_len:
            labs = labs[:cur_len]
        all_lab_list.append(labs)
    return all_emb_list, all_lab_list
def prepare_embeddings(data_path: str, model_name: str, cache_dir: str, device: str, tokens, labels):
    print("Starting to build dataset embeddings...")
    tokenizer, bert, device = build_bert(model_name, cache_dir, device)
    embeddings_list, aligned_labels_list = compute_all_embeddings_list(tokenizer, bert, tokens, labels, device)
    del bert
    del tokenizer
    torch.cuda.empty_cache()
    return embeddings_list, aligned_labels_list
def flatten_data(embeddings_list: List[np.ndarray], labels_list: List[List[int]]):
    if len(embeddings_list) == 0:
        return np.zeros((0, 768), dtype=np.float32), [], []
    X = np.concatenate(embeddings_list, axis=0)
    Z = [x for sent in labels_list for x in sent]
    token_counts = [e.shape[0] for e in embeddings_list]
    return X, Z, token_counts
def compute_sentence_scores(token_scores: np.ndarray, token_counts: List[int], strategy: str) -> np.ndarray:
    scores = []
    idx = 0
    for cnt in token_counts:
        s = token_scores[idx: idx+cnt]
        idx += cnt
        if len(s) == 0:
            scores.append(0.0)
            continue
        if strategy == 'max':
            scores.append(float(np.max(s)))
        elif strategy == 'mean':
            scores.append(float(np.mean(s)))
        elif strategy == 'topk_mean_3':
            k = min(3, len(s))
            scores.append(float(np.mean(np.sort(s)[-k:])))
        elif strategy == 'topk_mean_5':
            k = min(5, len(s))
            scores.append(float(np.mean(np.sort(s)[-k:])))
        elif strategy == 'topk_mean_10':
            k = min(10, len(s))
            scores.append(float(np.mean(np.sort(s)[-k:])))
        else:
            scores.append(float(np.mean(s)))
    return np.array(scores)
def evaluate(epoch: int, token_scores: np.ndarray, token_labels: List[int], sent_scores: np.ndarray, sent_labels: List[int]):
    z = np.array(token_labels).astype(int)
    s = token_scores
    roc = roc_auc_score(z, s) if len(np.unique(z)) > 1 else 0.0
    p, r, _ = precision_recall_curve(z, s)
    pr = auc(r, p)
    y = np.array(sent_labels).astype(int)
    s_doc = sent_scores
    roc_doc = roc_auc_score(y, s_doc) if len(np.unique(y)) > 1 else 0.0
    p_doc, r_doc, _ = precision_recall_curve(y, s_doc)
    pr_doc = auc(r_doc, p_doc)
    print("\n")
    print(f"=== Epoch:{epoch} ===")
    print("=== Evaluation Results ===")
    print(f"[Token-level] ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
    print(f"[Doc-level  ] ROC-AUC: {roc_doc:.4f} | PR-AUC: {pr_doc:.4f}")
    return {
        'token_roc_auc': roc,
        'token_pr_auc': pr,
        'doc_roc_auc': roc_doc,
        'doc_pr_auc': pr_doc,
    }
def train_efficiency(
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
    print("\nStarting training SimpleToken model (efficiency analysis mode: test only in last epoch)...")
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
        print("Warning: No available token embeddings in training set, skipping training.")
        return model, None, None
    for epoch in range(1, epochs+1):
        idx = torch.randperm(n, device=device)
        X_shuf = X[idx]
        total_loss = 0.0
        count = 0
        epoch_start_time = time.time()
        for i in range(0, n, batch_size):
            q = X_shuf[i:i+batch_size]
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
            count += q.size(0)
        epoch_time = time.time() - epoch_start_time
        avg_loss = total_loss / count if count > 0 else 0.0
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Time: {epoch_time:.2f}s")
    print(f"\n=== Training completed, starting final test (Epoch {epochs}) ===")
    model.eval()
    with torch.no_grad():
        if test_embeddings.size > 0:
            q_test = torch.from_numpy(test_embeddings).to(device).float()
            s = model.score(q_test).cpu().numpy()
        else:
            s = np.zeros((0,), dtype=np.float32)
    token_scores = s
    sent_scores = compute_sentence_scores(token_scores, token_counts_test, doc_agg)
    metrics = evaluate(epochs, token_scores, flat_labels_test, sent_scores, y_test)
    return model, metrics, epochs
def main():
    parser = argparse.ArgumentParser(description='SimpleToken efficiency analysis experiment')
    parser.add_argument('--data', type=str, default='data/restaurant_review.npy', help='Data file path')
    parser.add_argument('--model_name', type=str, default='bert-base-cased', help='Pretrained model name')
    parser.add_argument('--cache_dir', type=str, default=None, help='Model cache directory')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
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
    parser.add_argument('--seeds', type=str, default=None, help='Multiple random seeds, comma-separated, e.g.: --seeds 42,43,44')
    parser.add_argument('--num_subspaces', type=int, default=12, help='Number of feature subspaces')
    args = parser.parse_args()
    if args.seeds is not None:
        seeds = [int(s) for s in re.split(r'[，,\s]+', args.seeds.strip()) if s != '']
    else:
        seeds = [args.seed]
    print("=" * 60)
    print("SimpleToken Efficiency Analysis Experiment")
    print("=" * 60)
    print(f"Dataset: {args.data}")
    print(f"Random seeds: {seeds}")
    print(f"Training epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')}")
    print("=" * 60)
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    stage4_times = []
    for seed_idx, sd in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Running seed {sd} ({seed_idx+1}/{len(seeds)})")
        print(f"{'='*60}")
        set_seed(sd)
        tokens, labels, sentence_labels = load_data(args.data)
        all_embeddings, all_aligned_labels = prepare_embeddings(
            args.data, args.model_name, args.cache_dir, device, tokens, labels
        )
        X_train_list, y_train, X_test_list, y_test, z_train_list, z_test_list = split_data(
            all_embeddings, sentence_labels, all_aligned_labels, random_state=sd
        )
        print("Flattening training set data...")
        train_X, train_Z, _ = flatten_data(X_train_list, z_train_list)
        print(f"Training token embedding shape: {train_X.shape}")
        print("Flattening test set data...")
        test_X, flat_labels_test, token_counts_test = flatten_data(X_test_list, z_test_list)
        if train_X.shape[0] > 0:
            emb_dim = train_X.shape[1]
        elif test_X.shape[0] > 0:
            emb_dim = test_X.shape[1]
        else:
            emb_dim = 768
        print("\n[Stage 4] Training model")
        stage4_start = time.time()
        net = SimpleTokenModel(
            emb_dim=emb_dim,
            num_subspaces=args.num_subspaces
        )
        net, best_metrics, best_epoch = train_efficiency(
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
        stage4_time = time.time() - stage4_start
        stage4_times.append(stage4_time)
        print(f"Stage 4 time (training+testing): {stage4_time:.2f}s")
    print("\n" + "=" * 60)
    print("Efficiency Analysis Results Summary (multiple seeds)")
    print("=" * 60)
    avg_stage4 = np.mean(stage4_times)
    std_stage4 = np.std(stage4_times)
    print(f"Stage 4 - Training+Testing: {avg_stage4:.2f}s ± {std_stage4:.2f}s")
    print("=" * 60)
if __name__ == '__main__':
    main()