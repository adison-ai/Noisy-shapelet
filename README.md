<div align="center">

# Noisy-shapelet: A Neuro-Symbolic Approach for Instance-level Noisy Label Learning on Time Series Classification

**Xianhui Jiang<sup>1</sup>, Tian He<sup>2,3</sup>, Zhigang Li<sup>3,*</sup>**

<sup>1</sup>School of Computer Science, Northwestern Polytechnical University, Xi'an, China<br>
<sup>2</sup>School of Astronautics, Beihang University, Beijing, China<br>
<sup>3</sup>QiYuanLab, Beijing, China<br>
<sub>(*Corresponding author)</sub>

</div>

---

PyTorch implementation of **"Noisy-shapelet: A Neuro-Symbolic Approach for Instance-level Noisy Label Learning on Time Series Classification (AAAI-27)"**. The [Supplementary Materials](Supplementary%20Materials.pdf) are also provided in this repository.

> **Abstract:** Real-world time series classification (TSC) datasets are frequently corrupted by class-confusable noisy labels, which severely degrade pure neural network baselines. We propose **Noisy-shapelet**, a neuro-symbolic TSC framework that combines interpretable shapelet representations with part-level soft-label supervision and gradual EMA label updating, achieving an average gain of **+5.48 percentage points** over the strongest baseline (Shapelet) and **+15.17 percentage points** over neural baselines while preserving decision interpretability. We further introduce two controlled, class-confusable instance-level noisy label generation methods (**`ins_feat`** and **`ins_cond`**) for realistic TSC evaluation.

---

## 1. Overview

<p align="center">
  <img src="figure/structure.png" width="95%" alt="Overall structure of Noisy-shapelet">
</p>
<p align="center"><em>Figure 1: Overall structure of Noisy-shapelet, consisting of four modules: Shapelet Model Warm-up Learning, Acquiring a Clean Subset, Multiple Shapelets Feature Fitting, and Noisy Label Gradual Updating.</em></p>

<p align="center">
  <img src="figure/avg-time-acc.png" width="60%" alt="Average training time vs. prediction accuracy">
</p>
<p align="center"><em>Figure 2: Average training time (s) vs. average prediction accuracy (%) across three TSC datasets (HAR, CWRU, Epilepsy) under eight instance-level noisy label settings on a single NVIDIA RTX 5090 GPU.</em></p>

---

## 2. Methodology

**Noisy-shapelet** comprises four tightly coupled modules:

1. **Shapelet Model Warm-up Learning:** Trains a standard differentiable Shapelet model for 20 warm-up epochs to initialize a shapelet set $`\mathbf{S} = \{S_0, \dots, S_{n-1}\}`$ and equip the primary classifier $f_1(\cdot)$ with preliminary discriminative capability.
2. **Acquiring a Clean Subset:** In each robust training epoch, every sample $x_i$ is compared against its top-*nn* nearest neighbors ($`nn = \max(5, \lfloor 0.01 \times N_{\text{train}} \rfloor)`$, self-excluded) by cosine similarity in shapelet feature space $\mathbf{s}$. If the strict majority neighbor label matches $\tilde{y}_i$, $x_i$ enters the clean subset $\mathcal{C}$; otherwise, it enters the noisy subset $\mathcal{N}$.
3. **Multiple Shapelets Feature Fitting:** Using $\mathcal{C}$, each shapelet $S$ estimates a latent class-probability distribution $p_S(c)$ from its top-*k* closest clean samples ($`k = \min(\max(1, \lfloor 0.01 \times |\mathcal{C}| \rfloor), 10)`$). Each sample $x_i$ then aggregates $p_S(c)$ over its top-*m* ($m=2$) length-normalized best-matching shapelets to form a **part-level soft label** $y_{\text{soft}}$. An auxiliary classifier $f_2(\cdot)$ is trained with $`\mathcal{L}_{\text{part}} = \alpha \cdot CE(f_2(\mathbf{s}), y_{\text{soft}})`$ ($\alpha=1.0$) to refine shapelet shapes and amplitudes without interfering with $f_1(\cdot)$.

<p align="center">
  <img src="figure/part-v2.png" width="90%" alt="Part-level soft label generation">
</p>
<p align="center"><em>Figure 3: Illustration of part-level soft-label (y<sub>soft</sub>) generation in Multiple Shapelets Feature Fitting (shown on CWRU with m = 2).</em></p>

4. **Noisy Label Gradual Updating:** To steadily reduce the effective noise rate $\eta$ without amplifying erroneous corrections, target labels $y_t$ are updated via Exponential Moving Average (EMA, $\beta=0.8$):

```math
y_t = \begin{cases}
\tilde{y}, & \text{if } x \in \mathcal{C} \\
\beta \cdot y_{t-1} + (1 - \beta) \cdot \hat{y}, & \text{if } x \in \mathcal{N}
\end{cases}
```

The overall robust training objective is:

```math
\mathcal{L} = CE(f_1(\mathbf{s}), y_t) + \alpha \cdot CE(f_2(\mathbf{s}), y_{\text{soft}}) + \gamma \cdot \text{dists} + \delta \cdot \text{sims}
```

---

## 3. Why Is Noisy-shapelet More Effective?

- **Inherent Robustness of Symbolic Shapelet Features:** When trained on instance-level noisy labels, pure neural baselines struggle to distinguish feature-similar classes and tend to overfit corrupted annotations. Conversely, symbolic shapelet features base predictions on **local subsequence shapes and amplitudes** closely matching raw waveforms rather than solely fitting noisy labels—allowing even the plain Shapelet backbone to outperform pure neural architectures by **+16.93%** and noisy-label neural baselines by **+9.69%**.
- **Multi-Module Synergy on the Shapelet Backbone:** Built upon the Shapelet backbone, multiple noise-robust modules cooperate and reinforce each other across epochs:
  - *Warm-up* establishes an initial feature space where *clean-subset selection* identifies reliable samples without trusting all annotations.
  - *Multiple shapelets feature fitting* ($\mathcal{L}_{\text{part}}$) prevents shapelet representations from overfitting wrong labels via the auxiliary head $f_2(\cdot)$.
  - *Gradual EMA label updating* directly lowers the effective noise rate $\eta$ (removing label updating drops average accuracy by **7.38%**) while preventing aggressive hard-label updates from causing collapse under high noise (removing EMA causes a **4.33%** drop).
  - Cleaner representations improve subsequent sample selection and label correction, forming a positive feedback loop until robust convergence (**+5.48%** over Shapelet; **+15.17%** over neural baselines).

---

## 4. Instance-level Noisy Label Generation (`ins_feat` & `ins_cond`)

Prior TSC noisy-label evaluations rely heavily on synthetic random noise (`Sym`, `Asym`, `S+A`), which assumes independent or hand-specified class flips and fails to reflect real-world inter-class confusion. We introduce two instance-level noise generators driven by a lightweight weak classifier $f_w(\cdot)$ trained on a few-shot class-balanced subset $\mathcal{S}$:

- **`ins_feat` (Instance-feature Noisy Label):** Directly uses the underfitted predictions $\tilde{y}_i = f_w(x_i)$ as noisy labels, naturally capturing feature-level ambiguity between semantically similar classes.
- **`ins_cond` (Instance-conditional-flip Noisy Label):** Computes the instance-derived noise transition matrix $T = P(\tilde{y}\mid y)$ from the predictions of $f_w$ and flips each sample's label according to $T$. `Ins_cond` applies a class-indexed flip using $T$ estimated from $f_w$ trained on few-shot instances; thus, although the final flip is class-indexed, $T$ is instance-derived rather than a hand-specified class prior.

**Advantages:** Both methods produce **controlled, class-confusable noisy labels** that emulate real-world annotation errors (indirectly validated against human-annotated CIFAR-10N in the Supplementary Materials) without requiring domain expertise or costly manual labeling, offering a significantly more realistic and challenging benchmark than random-level noise.

---

## 5. Quick Start

### Environment

Tested with **Python 3.12**, **PyTorch 2.9.0** (CUDA 13.0 / cuDNN 9.12.0), `numpy`, `scipy`, `scikit-learn`, and `tqdm`.

```bash
pip install torch numpy scipy scikit-learn tqdm
```

### Repository Structure

```text
Noisy-shapelet/
├── data/
│   ├── HAR/             # Preprocessed .npy files (download from GitHub Releases)
│   ├── CWRU/            # Preprocessed .npy files (download from GitHub Releases)
│   ├── Epilepsy/        # Preprocessed .npy files (download from GitHub Releases)
│   └── DIY/             # Folder for custom datasets
├── figure/              # Paper figures
├── Supplementary Materials.pdf
├── demo.py              # End-to-end example script
├── generate_data.py     # Dataset loader & noisy label generator
├── main.py              # Training & evaluation entry for Noisy-shapelet / Shapelet
├── learning_shapelets.py# Core Noisy-shapelet model & training loop
├── utils.py             # Dataset loading, noise generation, and helper functions
└── nn_utils.py          # Weak classifier (FC_NN) for ins_feat / ins_cond
```

### Datasets

The preprocessed `.npy` files for the three benchmark datasets (**HAR**, **CWRU**, and **Epilepsy**) are provided in `data.zip` under [GitHub Releases](https://github.com/adison-ai/Noisy-shapelet/releases). Download and extract them into `./data/` (so that `train_data.npy`, `train_label.npy`, `test_data.npy`, and `test_label.npy` reside in `./data/HAR/`, `./data/CWRU/`, and `./data/Epilepsy/`).

### Using Your Own Dataset

Place four `.npy` files under `./data/DIY/` (or `./data/<your_dataset>/`) and pass `--dataset DIY` (or `--dataset <your_dataset>`):
- `train_data.npy`, `test_data.npy`: 3D float arrays of shape `(N, C, L)` (`N`: samples, `C`: channels, `1` for univariate, `L`: sequence length).
- `train_label.npy`, `test_label.npy`: 1D integer arrays of shape `(N,)` with contiguous class IDs `0, 1, ..., K-1`.
- *(Optional)* If you already have real noisy labels, place `train_noise_label.npy` of shape `(N_train,)` in the same folder and run `main.py` directly.

### Running Experiments

1. **Generate noisy labels (`generate_data.py`):**

```bash
# Instance-level noise (ins_1 = ins_feat, ins_2 = ins_cond; --label-noise = few-shot per class >= 1)
python generate_data.py --dataset HAR --noise-mode ins_1 --label-noise 20

# Random-level noise (sym / asym / sym+asym; --label-noise in [0.0, 1.0), 0.0 for clean)
python generate_data.py --dataset HAR --noise-mode sym --label-noise 0.40
```

2. **Train Noisy-shapelet or Shapelet (`main.py`):**

```bash
# Noisy-shapelet (default: --alpha 1.0; use --batch-size 32 for Epilepsy, 128 for HAR/CWRU)
python main.py --dataset HAR --batch-size 128 --alpha 1.0 --seed 42

# Plain Shapelet baseline (--alpha 0.0)
python main.py --dataset HAR --batch-size 128 --alpha 0.0 --seed 42
```

Or run the one-click example script `python demo.py`.

---

## 6. Experimental Results

All experiments follow the same evaluation protocol: **mean ± std** of last-5-epoch test accuracy across random seeds **42–44**. **Bold** indicates the best result and <u>underline</u> indicates the second-best (`None` denotes the noise-free baseline and is excluded from `Average`).

### Table 1: Instance-level Noisy Labels on HAR

| Noise type | Few shot | Noise rate | WDCNN | Transformer | SREA | CTW | Scale-teaching | ACTLL | Shapelet | Noisy-shapelet |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None** | -- | 0 | 92.76±0.17% | **94.79±0.44%** | 92.76±0.13% | 89.76±0.35% | <u>93.55±0.16%</u> | 90.87±0.50% | 91.43±0.29% | 90.06±0.30% |
| **Ins_feat** | 40 | 0.1855 | 78.07±0.17% | 76.49±0.67% | 77.39±0.53% | 79.93±0.75% | 79.17±0.55% | 74.87±0.32% | <u>83.38±0.63%</u> | **86.97±0.27%** |
| **Ins_feat** | 20 | 0.2810 | 68.86±0.06% | 67.39±0.24% | 67.22±0.16% | 70.40±0.41% | 68.22±1.04% | 66.78±0.42% | <u>79.16±0.25%</u> | **87.30±0.15%** |
| **Ins_feat** | 10 | 0.3671 | 58.39±0.34% | 57.99±0.31% | 54.81±0.49% | 58.72±0.26% | 56.86±0.63% | 60.25±0.93% | <u>72.33±1.16%</u> | **79.77±0.90%** |
| **Ins_feat** | 5 | 0.4476 | 51.75±0.47% | 50.54±0.26% | 47.84±0.30% | 50.83±0.19% | 49.18±0.14% | 52.54±0.95% | <u>67.25±1.09%</u> | **70.13±0.98%** |
| **Ins_cond** | 40 | 0.1881 | 87.59±0.53% | 81.48±1.16% | 80.42±0.29% | 88.28±0.88% | **92.76±0.40%** | 88.63±0.27% | 87.62±0.81% | <u>89.18±0.15%</u> |
| **Ins_cond** | 20 | 0.2828 | 77.62±0.45% | 71.91±1.12% | 70.65±6.72% | 79.07±1.78% | 81.02±0.24% | 82.74±0.53% | <u>84.50±1.37%</u> | **89.84±0.23%** |
| **Ins_cond** | 10 | 0.3656 | 70.37±0.73% | 63.62±1.58% | 56.54±1.72% | 60.84±2.20% | 63.38±2.92% | 74.16±1.30% | <u>83.23±0.91%</u> | **87.49±0.77%** |
| **Ins_cond** | 5 | 0.4483 | 63.34±0.25% | 59.35±0.93% | 44.82±0.02% | 50.05±0.83% | 46.88±0.61% | 62.39±0.39% | <u>73.27±1.71%</u> | **83.45±0.54%** |
| **Average** | | | 69.50% | 66.10% | 62.46% | 67.27% | 67.18% | 70.30% | <u>78.84%</u> | **84.27%** |

### Table 2: Instance-level Noisy Labels on CWRU

| Noise type | Few shot | Noise rate | WDCNN | Transformer | SREA | CTW | Scale-teaching | ACTLL | Shapelet | Noisy-shapelet |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None** | -- | 0 | <u>99.45±0.05%</u> | 99.31±0.09% | 98.27±0.11% | 95.09±0.41% | **99.99±0.02%** | 91.19±1.00% | 98.45±0.03% | 98.08±0.07% |
| **Ins_feat** | 40 | 0.3811 | 66.18±0.44% | 65.21±1.23% | 59.06±1.41% | 67.40±0.45% | **95.18±0.40%** | 59.77±0.57% | 89.84±0.51% | <u>92.28±0.93%</u> |
| **Ins_feat** | 20 | 0.5502 | 47.16±0.65% | 46.81±0.80% | 43.86±1.54% | 51.54±0.86% | 80.33±0.77% | 45.26±0.33% | <u>84.67±0.22%</u> | **86.30±0.80%** |
| **Ins_feat** | 10 | 0.6810 | 33.65±0.29% | 32.54±0.42% | 31.53±0.53% | 33.23±0.66% | 50.88±0.57% | 34.24±0.52% | <u>76.52±0.51%</u> | **86.90±0.38%** |
| **Ins_feat** | 5 | 0.7373 | 26.34±0.23% | 26.70±0.66% | 25.86±0.64% | 25.53±1.08% | 40.13±0.32% | 29.07±0.26% | <u>74.64±1.00%</u> | **87.46±1.02%** |
| **Ins_cond** | 40 | 0.3837 | 72.84±0.12% | 70.89±0.58% | 61.58±0.66% | 76.98±0.47% | 88.28±1.12% | 81.40±2.00% | <u>90.20±0.44%</u> | **92.56±0.76%** |
| **Ins_cond** | 20 | 0.5480 | 56.76±0.59% | 56.71±0.43% | 53.05±1.70% | 61.14±1.16% | 80.69±0.05% | 62.84±1.22% | <u>84.47±0.84%</u> | **86.95±0.40%** |
| **Ins_cond** | 10 | 0.6850 | 39.13±0.61% | 42.91±2.03% | 31.84±1.51% | 42.83±0.98% | 52.40±0.35% | 48.07±0.74% | <u>70.12±1.37%</u> | **85.48±0.29%** |
| **Ins_cond** | 5 | 0.7390 | 32.88±0.52% | 33.82±0.31% | 40.62±1.25% | 37.78±0.47% | 40.65±0.54% | 44.21±2.31% | <u>70.45±0.57%</u> | **85.73±0.61%** |
| **Average** | | | 46.87% | 46.95% | 43.43% | 49.55% | 66.07% | 50.61% | <u>80.11%</u> | **87.96%** |

### Table 3: Instance-level Noisy Labels on Epilepsy

| Noise type | Few shot | Noise rate | WDCNN | Transformer | SREA | CTW | Scale-teaching | ACTLL | Shapelet | Noisy-shapelet |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None** | -- | 0 | 91.54±0.87% | <u>96.18±1.50%</u> | 73.86±1.81% | 86.52±1.34% | **96.33±0.18%** | 69.37±0.79% | 92.22±1.61% | 92.75±1.65% |
| **Ins_feat** | 20 | 0.1533 | 76.76±0.77% | 81.59±1.14% | 67.96±1.26% | 73.53±3.09% | <u>87.10±0.94%</u> | 61.35±0.90% | 86.72±2.08% | **89.76±1.00%** |
| **Ins_feat** | 10 | 0.2993 | 66.38±3.70% | 67.92±3.45% | 61.46±0.82% | 64.44±1.92% | <u>74.93±1.14%</u> | 52.80±0.80% | 73.91±1.79% | **77.87±1.71%** |
| **Ins_feat** | 5 | 0.3358 | 64.01±1.23% | 68.41±0.31% | 59.75±0.47% | 65.94±1.75% | 70.53±0.92% | 55.94±0.59% | <u>73.24±0.56%</u> | **77.73±1.06%** |
| **Ins_feat** | 2 | 0.4891 | 54.44±2.95% | 52.94±0.76% | 54.11±0.18% | 51.30±0.94% | 53.34±4.18% | 49.62±0.53% | <u>55.32±2.20%</u> | **56.38±0.12%** |
| **Ins_cond** | 20 | 0.1241 | 81.45±1.48% | 89.42±0.89% | 68.33±1.62% | 79.90±1.35% | **92.27±0.80%** | 68.99±1.98% | 89.13±0.92% | <u>91.35±1.26%</u> |
| **Ins_cond** | 10 | 0.2628 | 67.68±4.08% | 75.75±3.88% | 58.08±0.68% | 72.61±2.09% | 73.43±0.72% | 60.68±0.96% | <u>80.72±0.94%</u> | **84.88±1.40%** |
| **Ins_cond** | 5 | 0.3066 | 64.73±2.07% | 67.92±0.69% | 58.58±0.77% | 70.09±0.77% | 70.05±1.57% | 60.63±2.53% | <u>80.20±1.54%</u> | **82.80±1.25%** |
| **Ins_cond** | 2 | 0.4818 | 61.50±1.54% | 56.72±1.81% | 48.75±0.45% | 49.95±1.32% | 53.82±1.50% | 45.17±0.65% | <u>63.09±0.91%</u> | **67.01±1.21%** |
| **Average** | | | 67.12% | 70.08% | 59.63% | 65.97% | 71.93% | 56.90% | <u>75.29%</u> | **78.47%** |

### Table 4: Random-level Noisy Labels (Sym / Asym / S+A) on HAR

| Noise type | Noise rate | WDCNN | Transformer | SREA | CTW | Scale-teaching | ACTLL | Shapelet | Noisy-shapelet |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sym** | 0.40 | 83.68±0.42% | 75.10±1.25% | 81.89±0.33% | 85.38±0.18% | **92.00±0.35%** | 84.65±0.39% | 88.33±0.28% | <u>89.38±0.17%</u> |
| **Sym** | 0.60 | 69.53±0.60% | 62.06±1.71% | 72.48±1.49% | 73.34±1.69% | <u>83.25±0.74%</u> | 73.96±0.45% | 79.35±1.48% | **88.89±0.44%** |
| **Asym** | 0.20 | 88.16±0.75% | 85.19±0.54% | 87.47±0.18% | 90.09±0.12% | **93.18±0.46%** | <u>90.75±0.35%</u> | 86.16±0.39% | 89.12±0.22% |
| **Asym** | 0.45 | 66.32±1.82% | 66.06±0.88% | <u>71.58±0.76%</u> | 71.19±2.40% | 66.49±1.17% | 67.21±5.42% | 56.87±0.76% | **84.28±0.55%** |
| **S+A** | 0.40 | 83.28±0.55% | 75.34±1.06% | 81.79±0.74% | 84.39±0.48% | **91.92±0.54%** | 85.37±0.12% | 84.52±1.97% | <u>89.38±0.25%</u> |
| **S+A** | 0.60 | 65.46±1.26% | 60.18±1.18% | 67.10±4.27% | 67.58±1.61% | 56.92±4.69% | <u>70.47±0.23%</u> | 64.33±3.70% | **86.95±0.43%** |
| **Average** | | 76.07% | 70.66% | 77.05% | 78.66% | <u>80.63%</u> | 78.74% | 76.59% | **88.00%** |

---

## 7. Visual Analysis

### Validity of Instance-level Noisy Labels (t-SNE on HAR)

<p align="center">
  <img src="figure/tsne-HAR.png" width="95%" alt="t-SNE visualization on HAR">
</p>
<p align="center"><em>Figure 4: t-SNE visualization of true, instance-level (ins_feat, ins_cond), and random-level (Sym, Asym, S+A) labels on 1,000 HAR training samples. Unlike random-level noise, ins_feat and ins_cond concentrate mislabeling along ambiguous class boundaries (e.g., classes 3 & 4 and classes 0, 1, 2) while leaving well-separated clusters (class 5) largely intact.</em></p>

### Interpretability Analysis of Noisy-shapelet (CWRU)

<p align="center">
  <img src="figure/shapelet-CWRU.png" width="95%" alt="Shapelet interpretability on CWRU">
</p>
<p align="center"><em>Figure 5: Interpretability visualization on CWRU (ins_feat, few-shot=20), showing Shapelet 85 and its top-6 nearest training samples. Even when samples carry corrupted training labels, their close waveform alignment with class-specific shapelets enables accurate and interpretable predictions.</em></p>

---

## Acknowledgements

This implementation is built upon and improved from [Learning-Shapelets](https://github.com/benibaeumle/Learning-Shapelets). We thank the authors for making their code publicly available.
