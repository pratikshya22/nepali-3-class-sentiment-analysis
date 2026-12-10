# Comparative Analysis of Deep Learning Models for Nepali Sentiment Analysis

Controlled empirical comparison of recurrent neural networks (**LSTM**, **BiLSTM**, **GRU**) and Transformer encoders (**`Shushant/nepaliBERT`**, **`Rajan/NepaliBERT`**, **`bert-base-multilingual-cased`**), plus a validation-weighted **soft-vote ensemble**, for three-class (`negative`, `neutral`, `positive`) sentiment classification of Nepali social media text.

Developed for **CMP6228 / CMP6232 — Deep Neural Networks** (Sunway College Kathmandu / Birmingham City University, Academic Year 2025–26).

---

## Key Highlights

- **Best Single Model:** `Shushant/nepaliBERT` achieved **79.69% accuracy** and **79.74% macro-F1** on the held-out test set.
- **Soft-Vote Ensemble:** Combining all six models with weights proportional to validation macro-F1 reached **80.62% test accuracy** and **80.72% macro-F1**, crossing the 80% target without training a larger backbone.
- **Monolingual Pretraining > Parameter Count:** Both Nepali monolingual checkpoints (`Shushant/nepaliBERT` at 109.5M params and `Rajan/NepaliBERT` at 81.9M params) outperformed `mBERT` (177.9M params), while `BiLSTM` (9.6M params) matched `mBERT` within 0.03 points at a fraction of the compute cost.
- **Imbalance-Aware Protocol:** Shared preprocessing, stratified `70/15/15` split (`seed=42`), class-weighted / focal losses, and early stopping on **validation macro-F1** prevent majority-class shortcuts and neutral-class collapse.

The scores above are the final results reported in the assessment report. The notebook keeps outputs from a separate run, whose ensemble scored 80.70% accuracy and 80.79% macro-F1; some individual model scores also differ. Re-run the notebook to generate a consistent set of results.

---

## Experimental Setup & Dataset

### Dataset (`raygx/NepCov19TweetsPlus`)

Following the Assessment 1 proposal (which analyzed class imbalance in the original 33,247-tweet `NepCOV19Tweets` dataset where the neutral class was only 14.3%), Assessment 2 evaluates all models on the balanced **`NepCov19TweetsPlus`** corpus (**41,541 tweets**):

| Class | Count | Share |
|---|---|---|
| Negative | 13,598 | 32.7% |
| Neutral | 12,954 | 31.2% |
| Positive | 14,989 | 36.1% |
| **Total** | **41,541** | **100%** |

- **Stratified Split (`seed=42`):** `29,078` train (70%) / `6,231` validation (15%) / `6,232` test (15%).
- **Shared Preprocessing:**
  - Unicode NFC normalization and deduplication
  - URLs replaced with `<URL>` and `@`-mentions with `<USER>`
  - Emojis mapped to coarse polarity tokens (`<POS_EMOJI>`, `<NEG_EMOJI>`, `<EMOJI>`) instead of stripped
  - Nepali negation particles retained
  - Max sequence length fixed at `64` tokens (above the 95th percentile tweet length)
  - RNN vocabularies built strictly on the training split (`min_freq=2`); Transformers use their pretrained WordPiece vocabularies

### Hyperparameters

| Hyperparameter | Recurrent Models (LSTM / BiLSTM / GRU) | Transformers (NepaliBERT / mBERT) |
|---|---|---|
| Optimizer | `Adam` | `AdamW` |
| Learning Rate | `1 × 10⁻³` | `2 × 10⁻⁵` |
| Batch Size | `64–128` | `16–32` |
| Max Sequence Length | `64` | `64` |
| Regularization | Dropout `0.3–0.35`, grad clip `1.0` | Classifier dropout, weight decay, grad clip `1.0` |
| Early Stopping Criterion | Validation Macro-F1 | Validation Macro-F1 |
| Epoch Budget | Up to `12–18` | `3–6` |
| Loss Function | Class-weighted Cross-Entropy | Weighted / Focal Cross-Entropy |

---

## Test Set Results

### Model Comparison (Identical Splits & Preprocessing)

| Model | Test Accuracy (%) | Test Macro-F1 (%) | Parameters | Colab T4 GPU Time |
|---|---|---|---|---|
| **Soft-Vote Ensemble (6 models)** | **80.62** | **80.72** | — | — |
| **Shushant NepaliBERT** | **79.69** | **79.74** | `109.5M` | `~10.4 min` |
| Rajan NepaliBERT | 77.26 | 77.42 | `81.9M` | `~6.1 min` |
| BiLSTM | 76.27 | 76.34 | `9.6M` | `~4.0 min` |
| mBERT (`bert-base-multilingual-cased`) | 76.24 | 76.33 | `177.9M` | `~10.1 min` |
| LSTM | 75.74 | 75.81 | `8.0M` | `~2.0 min` |
| GRU | 75.34 | 75.39 | `7.7M` | `~1.6 min` |

### Context Against Prior Nepali COVID-Tweet Studies

| System | Accuracy (%) | Macro-F1 (%) | Notes |
|---|---|---|---|
| **Soft-Vote Ensemble (this work)** | **80.62** | **80.72** | Evaluated on `NepCov19TweetsPlus` |
| **Shushant NepaliBERT (this work)** | **79.69** | **79.74** | Evaluated on `NepCov19TweetsPlus` |
| BERT–LSTM (Tharu, Pokhrel, and Lamichhane, 2023) | 76.0 | ~76 | Related `NepCOV19Tweets` family |
| Hybrid SVM (Shahi, Sitaula, and Paudel, 2022) | 72.1 | — | Related `NepCOV19Tweets` family |
| CNN Ensemble (Sitaula et al., 2021) | 68.7 | — | Original imbalanced `NepCOV19Tweets` |

*(Note: `NepCov19TweetsPlus` is a more class-balanced extension of the original `NepCOV19Tweets` dataset, so gains reflect both stronger modeling/ensembling and improved class balance.)*

---

## Repository Contents

- [`Pratikshya_Karki_DNN_notebook.ipynb`](Pratikshya_Karki_DNN_notebook.ipynb) — Main end-to-end experiment notebook (Colab T4 GPU) covering data loading (`raygx/NepCov19TweetsPlus`), EDA, shared Devanagari preprocessing, LSTM / BiLSTM / GRU / `Rajan/NepaliBERT` / `mBERT` / `Shushant/nepaliBERT` training, evaluation, and validation-weighted soft-vote ensembling.
- [`final-nepalibert-bank-sentiment.ipynb`](final-nepalibert-bank-sentiment.ipynb) — Companion notebook fine-tuning `Shushant/nepaliBERT` on `Shushant/NepaliSentiment` as a base model for bank-domain sentiment adaptation.

---

## How to Run

1. Open [`Pratikshya_Karki_DNN_notebook.ipynb`](Pratikshya_Karki_DNN_notebook.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run the notebook from top to bottom. The dependency-install cell installs the required packages; the public dataset and pretrained model checkpoints are downloaded as needed.
3. The notebook uses the Colab `/content/nepali_final` workspace and expects a CUDA GPU. Google Drive mounting and credentials are not required.

Assessment PDFs are intentionally excluded from the repository by `.gitignore`.

---

## Limitations & Ethical Considerations

- **Domain & Split Scope:** Experiments use a single stratified split on pandemic-era tweets (`NepCov19TweetsPlus`); multi-seed confidence intervals and cross-domain transfer (e.g., product reviews or Romanized code-mixed text) are left for future work.
- **Ethics:** The corpus contains public, source-anonymized tweets with no re-identification attempted. Because sentiment classifiers are dual-use and pandemic discourse carries temporal/demographic bias, per-class metrics and macro-F1 are reported alongside accuracy.

---

**Author:** Pratikshya Karki<br>
**Module:** CMP6228 / CMP6232 — Deep Neural Networks (Sunway College Kathmandu / Birmingham City University)
