<div align="center">
  <h1>🌟 SIM</h1>
  <h3>Subspace Interaction-based Method for Token-Level Text Anomaly Detection</h3>
</div>

SIM identifies fine-grained anomalous tokens within text by amplifying hidden local anomaly signals and counteracting the inherent semantic smoothing of Pre-trained Language Models (PLMs), providing highly interpretable and precise token-level anomaly scoring.

# 📊 Overview

![pipline](README.assets/pipline.png)

Unlike traditional distance-based scoring where subtle anomalies are drowned out by redundant global features (*Local Anomaly Signal Dilution*) or masked by PLMs (*Over-smoothing Effect*), SIM dynamically isolates and amplifies token abnormalities through three core mechanisms:

* 🧩 **Subspace Interaction-based Detector** — High-dimensional token embeddings are decoupled into multiple low-dimensional feature subspaces. A cross-subspace self-attention mechanism is then applied to dynamically capture interactions between these subspaces, effectively amplifying localized anomaly signals that are hidden within specific dimensions.
* 🧠 **Hard Pseudo-Anomaly Generation** — To counteract the tendency of PLMs to smooth out surface anomalies (e.g., subtle grammatical errors), a distance perturbation mechanism is introduced. It artificially constructs pseudo-anomalous tokens that are highly similar to normal tokens in the latent space but lack meaningful syntactic structures, forcing the model to look beyond naive semantic similarity.
* 🎯 **Probabilistic Boundary Loss** — A dedicated loss function utilizes the mean and variance of normal data's anomaly scores to establish a robust statistical boundary. It standardizes anomaly scores into statistical distances, explicitly enforcing anomalous instances to deviate significantly from the normal distribution center.

**🏆 Key Contributions:** 
Ultimately, SIM pioneers a new perspective in the field by moving beyond the traditional paradigm of global token embeddings, being the first to exploit fine-grained subspace interaction dynamics for token-level text anomaly detection. By seamlessly integrating the lightweight subspace-aware detector with a hard pseudo-anomaly generation module and a rigorous probabilistic boundary loss, the proposed framework effectively neutralizes the pervasive over-smoothing effect. Extensive empirical evaluations across multiple real-world benchmark datasets demonstrate that SIM not only achieves superior state-of-the-art performance at both the token and document levels, but also delivers remarkable efficiency, robustness, and profound interpretability.







# 📁 Files

```
SIM/
├── data/                           # Datasets
│   ├── grammar.npy                 	# Grammar
│   ├── restaurant_review.npy       	# Restaurant
│   └── sms_spam.npy                	# SMS spam
├── main.py                         # Main Result
├── model.py                        # Model
├── grid_search.py                  # Grid search for hyperparameter tuning
├── ablation/                       # Ablation study
│   ├── wo_prob_loss/                 	# Without Probabilistic Boundary Loss
│   ├── wo_sub_int/               		# Without Subspace Interaction-based Anomaly Detector
│   └── wo_hard_gen/                  	# Without Hard Pseudo-anomaly Generation
├── casestudy/                      # Interpretability analysis
├── efficiency/                     # Efficiency analysis
├── tsne/                           # Figure1:t-SNE visualization
├── heatmap/                        # Figure2:BERT similarity heatmap visualization
└── robustness/                     # Robustness analysis
```









# 🚀 Quick Start

### Main Results

```python
conda activate SIM
cd /path/to/SIM
export HF_ENDPOINT=https://hf-mirror.com
```

> Running the model requires downloading BERT embeddings from HuggingFace. In practice, we found that downloading from a mirror site is much faster. Therefore, we recommend setting the mirror site by running:
>
> - export HF_ENDPOINT=https://hf-mirror.com


```python
# Grammar dataset
python main.py --data data/grammar.npy --seeds 41,42,43 \
--repulsion_scale 0.5 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 5 --batch_size 64 \
--dev_conf_margin 0.2 --num_subspaces 12

=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.7214 ± 0.0299 | PR-AUC: 0.0522 ± 0.0069
[Doc-level  ] ROC-AUC: 0.7010 ± 0.0512 | PR-AUC: 0.3535 ± 0.0962
Sum(ROC-AUC): 1.4224 ± 0.0371
```

```python
# Restaurant review dataset
python main.py --data data/restaurant_review.npy --seeds 41,42,43 \
--repulsion_scale 0.3 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 7 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 1

=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.7478 ± 0.0258 | PR-AUC: 0.1782 ± 0.0227
[Doc-level  ] ROC-AUC: 0.9575 ± 0.0040 | PR-AUC: 0.8313 ± 0.0199
Sum(ROC-AUC): 1.7053 ± 0.0275
```

```python
# SMS spam dataset
python main.py --data data/sms_spam.npy --seeds 41,42,43 \
--repulsion_scale 0.7 --anomaly_ratio 0.1 --lr_disc 0.001 --epochs 5 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 12

=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.9844 ± 0.0047 | PR-AUC: 0.2874 ± 0.1076
[Doc-level  ] ROC-AUC: 0.8853 ± 0.0212 | PR-AUC: 0.4828 ± 0.0672
Sum(ROC-AUC): 1.8697 ± 0.0250
```



### Hyperparameter Experiments

```bash
# Grammar dataset
python grid_search.py --data data/grammar.npy --batch_size 64 --num_subspaces 12

# Restaurant review dataset
python grid_search.py --data data/restaurant_review.npy --batch_size 16 --num_subspaces 1

# SMS spam dataset
python grid_search.py --data data/sms_spam.npy --batch_size 16 --num_subspaces 12
```

Results will be saved to `grid_runs/grid_search_results_{datasets}.xlsx` 



### Ablation Experiments

#### 1. Without Probabilistic Boundary Loss (wo_prob_loss)
Replaces the Probabilistic Boundary Loss with standard BCE loss.

```bash
cd ablation/wo_prob_loss

python main.py --data ../../data/grammar.npy --seeds 41,42,43 \
--repulsion_scale 0.5 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 5 --batch_size 64 \
--num_subspaces 12
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.6286 ± 0.0729 | PR-AUC: 0.0462 ± 0.0157
[Doc-level  ] ROC-AUC: 0.5758 ± 0.0572 | PR-AUC: 0.2236 ± 0.0323
Sum(ROC-AUC): 1.2044 ± 0.1299

python main.py --data ../../data/restaurant_review.npy --seeds 41,42,43 \
--repulsion_scale 0.3 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 7 --batch_size 16 \
--num_subspaces 1
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.5950 ± 0.0352 | PR-AUC: 0.0790 ± 0.0209
[Doc-level  ] ROC-AUC: 0.9268 ± 0.0252 | PR-AUC: 0.7431 ± 0.0710
Sum(ROC-AUC): 1.5218 ± 0.0600

python main.py --data ../../data/sms_spam.npy --seeds 41,42,43 \
--repulsion_scale 0.7 --anomaly_ratio 0.1 --lr_disc 0.001 --epochs 5 --batch_size 16 \
--num_subspaces 12
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.6060 ± 0.2839 | PR-AUC: 0.0198 ± 0.0139
[Doc-level  ] ROC-AUC: 0.5475 ± 0.0306 | PR-AUC: 0.2239 ± 0.0222
Sum(ROC-AUC): 1.1534 ± 0.3095
```

#### 2. Without Subspace Interaction-based Anomaly Detector (wo_sub_int)
Removes the subspace interaction mechanism, using a simple 2-layer MLP instead.

```bash
cd ablation/wo_sub_int

python main.py --data ../../data/grammar.npy --seeds 41,42,43 \
--repulsion_scale 0.5 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 5 --batch_size 64 \
--dev_conf_margin 0.2
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.5977 ± 0.0946 | PR-AUC: 0.0411 ± 0.0112
[Doc-level  ] ROC-AUC: 0.5756 ± 0.0278 | PR-AUC: 0.2145 ± 0.0237
Sum(ROC-AUC): 1.1733 ± 0.1034

python main.py --data ../../data/restaurant_review.npy --seeds 41,42,43 \
--repulsion_scale 0.3 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 7 --batch_size 16 \
--dev_conf_margin 1
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.7135 ± 0.0435 | PR-AUC: 0.1596 ± 0.0268
[Doc-level  ] ROC-AUC: 0.9523 ± 0.0055 | PR-AUC: 0.8200 ± 0.0328
Sum(ROC-AUC): 1.6658 ± 0.0488

python main.py --data ../../data/sms_spam.npy --seeds 41,42,43 \
--repulsion_scale 0.7 --anomaly_ratio 0.1 --lr_disc 0.001 --epochs 5 --batch_size 16 \
--dev_conf_margin 1
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.4939 ± 0.1786 | PR-AUC: 0.0099 ± 0.0040
[Doc-level  ] ROC-AUC: 0.4562 ± 0.0142 | PR-AUC: 0.1470 ± 0.0009
Sum(ROC-AUC): 0.9502 ± 0.1914
```

#### 3. Without Hard Pseudo-anomaly Generation (wo_hard_gen)
Replaces distance perturbation mechanism with Gaussian noise.

```bash
cd ablation/wo_hard_gen

python main.py --data ../../data/grammar.npy --seeds 41,42,43 \
--sigma 0.015 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 5 --batch_size 64 \
--dev_conf_margin 0.2 --num_subspaces 12
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.4866 ± 0.0659 | PR-AUC: 0.0274 ± 0.0034
[Doc-level  ] ROC-AUC: 0.6246 ± 0.1052 | PR-AUC: 0.2442 ± 0.0694
Sum(ROC-AUC): 1.1112 ± 0.0625

python main.py --data ../../data/restaurant_review.npy --seeds 41,42,43 \
--sigma 0.015 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 7 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 1
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.4319 ± 0.1509 | PR-AUC: 0.0149 ± 0.0070
[Doc-level  ] ROC-AUC: 0.7316 ± 0.0283 | PR-AUC: 0.1661 ± 0.0286
Sum(ROC-AUC): 1.1635 ± 0.1496

python main.py --data ../../data/sms_spam.npy --seeds 41,42,43 \
--sigma 0.015 --anomaly_ratio 0.1 --lr_disc 0.001 --epochs 5 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 12
=== Multi-seed results summary (Summary of last epoch metrics for each seed) ===
Seeds: [41, 42, 43]
[Token-level] ROC-AUC: 0.4937 ± 0.3960 | PR-AUC: 0.1100 ± 0.1464
[Doc-level  ] ROC-AUC: 0.6289 ± 0.1998 | PR-AUC: 0.2816 ± 0.1743
Sum(ROC-AUC): 1.1227 ± 0.5784
```



### Additional Analyses

#### Efficiency Analysis
```bash
cd efficiency
python efficiency_analysis.py --data ../data/grammar.npy --seeds 41,42,43 --epochs 5 --batch_size 64

============================================================
Efficiency Analysis Results Summary (multiple seeds)
============================================================
Stage 4 - Training+Testing: 0.77s ± 0.58s
============================================================
```

#### Robustness Analysis
```bash
cd robustness
python robustness_analysis.py --data ../data/grammar.npy --seeds 0 \
--repulsion_scale 0.5 --anomaly_ratio 0.5 --lr_disc 0.0001 --epochs 8 --batch_size 64 \
--dev_conf_margin 1 --num_subspaces 12 \
--pollution_ratios "0, 0.025, 0.05, 0.075, 0.10"

=== Multi-seed results summary ([Summary] Robustness experiment p=0.0, epoch 8) ===
Seeds: [0]
[Token-level] ROC-AUC: 0.7383 ± 0.0000 | PR-AUC: 0.0568 ± 0.0000
[Doc-level  ] ROC-AUC: 0.5889 ± 0.0000 | PR-AUC: 0.2134 ± 0.0000
Sum(ROC-AUC): 1.3272 ± 0.0000
=== Multi-seed results summary ([Summary] Robustness experiment p=0.025, epoch 8) ===
Seeds: [0]
[Token-level] ROC-AUC: 0.7319 ± 0.0000 | PR-AUC: 0.0546 ± 0.0000
[Doc-level  ] ROC-AUC: 0.6269 ± 0.0000 | PR-AUC: 0.2328 ± 0.0000
Sum(ROC-AUC): 1.3588 ± 0.0000
=== Multi-seed results summary ([Summary] Robustness experiment p=0.05, epoch 8) ===
Seeds: [0]
[Token-level] ROC-AUC: 0.6835 ± 0.0000 | PR-AUC: 0.0445 ± 0.0000
[Doc-level  ] ROC-AUC: 0.5956 ± 0.0000 | PR-AUC: 0.2282 ± 0.0000
Sum(ROC-AUC): 1.2790 ± 0.0000
=== Multi-seed results summary ([Summary] Robustness experiment p=0.075, epoch 8) ===
Seeds: [0]
[Token-level] ROC-AUC: 0.6819 ± 0.0000 | PR-AUC: 0.0477 ± 0.0000
[Doc-level  ] ROC-AUC: 0.5728 ± 0.0000 | PR-AUC: 0.2632 ± 0.0000
Sum(ROC-AUC): 1.2548 ± 0.0000
=== Multi-seed results summary ([Summary] Robustness experiment p=0.1, epoch 8) ===
Seeds: [0]
[Token-level] ROC-AUC: 0.6864 ± 0.0000 | PR-AUC: 0.0464 ± 0.0000
[Doc-level  ] ROC-AUC: 0.5662 ± 0.0000 | PR-AUC: 0.1975 ± 0.0000
Sum(ROC-AUC): 1.2526 ± 0.0000
```

#### Interpretability analysis
```bash
cd casestudy
python run_casestudy.py --data ../data/grammar.npy --seed 42 \
--repulsion_scale 0.5 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 5 --batch_size 64 \
--dev_conf_margin 0.2 --num_subspaces 12

python run_casestudy.py --data ../data/restaurant_review.npy --seed 42 \
--repulsion_scale 0.3 --anomaly_ratio 0.7 --lr_disc 0.001 --epochs 7 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 1

python run_casestudy.py --data ../data/sms_spam.npy --seed 42 \
--repulsion_scale 0.7 --anomaly_ratio 0.1 --lr_disc 0.001 --epochs 5 --batch_size 16 \
--dev_conf_margin 1 --num_subspaces 12
```

> In this paper, we show the case:
>
> - grammar_anomaly_01.xlsx
> - restaurant_review_anomaly_01.xlsx
> - sms_spam_anomaly_25.xlsx
>   (This is because other case text's length is **too long**!  So we choose a short text!)





#### Visualization

**Figure1: t-SNE Visualization:**

```bash
cd tsne
python plot_tsne_figure1b.py
```

**Figure2: BERT Similarity Heatmap:**

```bash
cd heatmap
python plot_bert_similarity_heatmap.py
```







## 📊 Datasets

- **Grammar**: Grammatical error dataset.
- **Restaurant Review**: Negative sentiment dataset.
- **SMS Spam**: Text corruption dataset.







## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{sim2026,
  title={SIM: Subspace Interaction-based Method for Token-Level Text Anomaly Detection},
  year={2026}
}
```





## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.





