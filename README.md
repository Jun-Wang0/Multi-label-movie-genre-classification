# Multi-label Movie Genre Classification via Multi-source Text Fusion

> **Official Implementation** of the research: *"Multi-label movie genre classification using multi-source text fusion and transformer-enhanced multi-model ensemble"*

---

## 1. Description
This repository accompanies the study of how movie titles, summaries, and plot synopses contribute to multi-label genre prediction. The manuscript evaluates a shared Transformer for combining text representations and a multilayer perceptron for combining model predictions.

---

## 2. Dataset Information

Our team compiled the study records from the Internet Movie Database (IMDb). The published CSV files contain **4,429 movie records** across **27 genre labels**.

| Study split | File | Data rows (excluding the header) |
| --- | --- | ---: |
| Training | [train_data.csv](datasets/train_data.csv) | 3,499 |
| Test | [test_data.csv](datasets/test_data.csv) | 930 |

The first three columns are `title`, `summaries` (shorter plot description), and `synopsis` (longer plot account). The remaining 27 columns are binary genre indicators. A record can have multiple genres. Titles can repeat, and the CSV files do not include IMDb title identifiers. The version used for the study can be inspected in the [fixed dataset snapshot](https://github.com/Jun-Wang0/Multi-label-movie-genre-classification/tree/adee7b4a5c87f39e8cc7ab992336a2eee1a0bf6a/datasets).

The [Zenodo archive for the study splits](https://doi.org/10.5281/zenodo.24749154) provides the training and test split index, genre label statistics, and a script for verifying local copies of the CSV files. The archive excludes the IMDb plot text.

The collection prioritized [IMDb feature films sorted by vote count](https://www.imdb.com/search/title/?title_type=feature&sort=num_votes,desc) with complete plot fields. Plot descriptions come from individual IMDb title pages. Reuse or redistribution of those texts is subject to the applicable IMDb terms and permissions. [IMDb data-use guidance](https://help.imdb.com/article/imdb/general-information/can-i-use-imdb-data-in-my-software/G5JTRESSHJBBHTGX).

---

## 3. Code Information
The repository includes the following implementation files:

| Folder | Example file | Purpose |
| --- | --- | --- |
| `TorchDataset/` | [EnsembleDataset.py](TorchDataset/EnsembleDataset.py) | Loads aligned inputs for the model branches. |
| `Model/` | [EnsembleInferenceModel.py](Model/EnsembleInferenceModel.py) | Loads component models for ensemble inference. |
| `train/` | [train_mlp.py](train/train_mlp.py) | Trains the model-output combiner. |
| `evaluation/` | [metrixCaler.py](evaluation/metrixCaler.py) | Computes label-wise accuracy, micro and macro scores, and Hamming loss. |

---

## 4. Methodology
The study examines the following stages:

1. **Data Preprocessing:** Cleaning, tokenizing, and padding multi-source text fields synchronously.
2. **Encoder Integration:** Extracting structural contextual embeddings using frozen/unfrozen RoBERTa and DeBERTa configurations.
3. **Transformer Fusion:** Modeling text interdependencies between Title, Synopsis, and Summary via cross-source **shared attention mechanisms**.
4. **Ensemble Meta-learning:** Feeding base-learner prediction probabilities into an optimized non-linear Multi-Layer Perceptron (MLP) to output final multi-label distributions.
5. **Multi-label Evaluation:** Comparing model configurations and examining per-genre performance.

Label-wise accuracy (Acc) is the proportion of movie–genre pairs for which the predicted binary label matches the reference label. Hamming loss (HL) is the proportion of pairs with mismatched labels.

---

## 5. Usage Instructions

The study splits are included in the [datasets directory](datasets/). Before running a training or evaluation script, set its dataset and checkpoint paths to the corresponding local files. The [training scripts](train/) and [evaluation routines](evaluation/) are organized separately.

---

## 6. Requirements
Ensure you have the following core Python libraries and dependencies installed:

```bash
pip install "torch>=1.10.0"
pip install "transformers>=4.15.0"
pip install "scikit-learn>=1.0.0"
pip install numpy pandas matplotlib seaborn
```
