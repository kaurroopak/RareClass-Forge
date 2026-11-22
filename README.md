# RareClass Forge

Prompt-guided synthetic text generation and data augmentation for low-resource intent classification.

## What it does
1. Loads a CSV containing `text` and `label` columns (column names can be selected in the UI).
2. Cleans rows and creates stratified train/validation/test partitions.
3. Identifies underrepresented labels in the training partition.
4. Uses FLAN-T5-small for prompt-guided generation of additional utterances for rare labels.
5. Filters candidates using text-quality, normalized duplicate and TF-IDF near-duplicate heuristics.
6. Compares TF-IDF + Logistic Regression trained on original versus augmented training data using the same held-out test set.

## Setup (Windows PowerShell)
```powershell
cd path\to\RareClass-Forge
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install PyTorch appropriate to your machine from https://pytorch.org/get-started/locally/ if the default `pip install torch` does not match your CPU/CUDA setup.

## Run
```powershell
streamlit run app.py
```
The included demo dataset is `data/sample/campus_intents.csv`. The first FLAN-T5-small run downloads model weights and may take time. CPU generation is supported but slower; a Colab GPU may be faster.

## Important methodology
- FLAN-T5-small is prompted at inference time; it is not fine-tuned in this project.
- Split the real dataset before generation. Synthetic data is generated from training examples only.
- The test partition is never used to generate synthetic samples or fit the classifier.
- Similarity checks are heuristics, not a guarantee of semantic label correctness.
- Synthetic augmentation does not guarantee improved performance; report actual results.

## Current implementation scope
This is a compact working MVP intended for a short project deadline. It supports CSV upload, class analysis, generation, heuristic validation, augmentation, and baseline-versus-augmented evaluation. Future work can add stronger label-consistency verification, multi-seed experiments, and per-class visualizations.
