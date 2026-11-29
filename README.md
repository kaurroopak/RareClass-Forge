# RareClass Forge
### Prompt-Guided Synthetic Text Generation and Data Augmentation for Low-Resource Intent Classification

RareClass Forge is a Generative AI-based text augmentation system designed to address class imbalance in intent classification. It uses a pretrained FLAN-T5 model to generate additional training sentences for underrepresented classes, filters low-quality and repetitive outputs, and evaluates whether the generated data improves classification performance.

The project combines synthetic text generation, multi-stage validation, data augmentation and machine learning evaluation in a single pipeline, with an interactive Streamlit application.

---

## 1. Problem Statement

In real-world chatbot datasets, some intents have hundreds of labelled examples, while others have very few. This creates a class imbalance problem.

A classifier trained on such data may favour majority classes and fail to recognise less frequent user queries.

Collecting and manually labelling additional examples is time-consuming. RareClass Forge explores whether a pretrained language model can generate useful additional training examples for these underrepresented classes.

The generated sentences are not used directly. They first pass through multiple quality and similarity checks before being added to the training data.

## 2. Key Features

- **Dataset Loading:** Supports CSV datasets containing text and label columns.
- **Class Imbalance Analysis:** Identifies underrepresented classes and calculates class distribution statistics.
- **Prompt-Guided Generation:** Uses FLAN-T5 to paraphrase real training examples in different writing styles.
- **Multi-Stage Validation:** Removes poor-quality, repeated, irrelevant and potentially mislabelled generated sentences.
- **Semantic Filtering:** Uses sentence embeddings and class centroids to screen generated samples based on meaning.
- **Synthetic Data Augmentation:** Combines accepted synthetic samples with original training data.
- **Model Evaluation:** Compares original and augmented training conditions using TF-IDF and Logistic Regression.
- **Interactive Interface:** Provides a Streamlit application for running the workflow.
- **Experiment Tracking:** Saves generated samples, validation decisions, evaluation metrics and experiment summaries.

## 3. System Architecture

The project is organised into five main layers.

| Layer | Responsibility | Important files |
|---|---|---|
| Data Layer | Dataset loading, cleaning, splitting and controlled imbalance | `banking77.py`, `data_loader.py` |
| Analysis Layer | Class distribution and rare-class identification | `analysis.py` |
| Generation Layer | Prompt construction and FLAN-T5 generation | `prompts.py`, `llm/`, `generator.py` |
| Validation Layer | Text filtering, duplicate checks and semantic screening | `textfilters.py`, `validator.py`, `semantic_filter.py` |
| Augmentation and Evaluation | Adding accepted samples and comparing classifiers | `augmenter.py`, `evaluator.py`, `experiment_runner.py` |

The system can be accessed through two interfaces:

- `app.py` – Interactive Streamlit application.
- `run_banking77.py` – Banking77 experimental launcher.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Generative Model | FLAN-T5-base |
| Model Framework | Hugging Face Transformers |
| Deep Learning Backend | PyTorch |
| Semantic Similarity | Sentence Transformers – all-MiniLM-L6-v2 |
| Text Representation | TF-IDF |
| Classification | Logistic Regression |
| Machine Learning Library | Scikit-learn |
| Data Processing | Pandas, NumPy |
| User Interface | Streamlit |
| Testing | Pytest |

The project uses open-source models and libraries. No paid AI API is required.

## 5. Dataset

### Banking77

The experimental evaluation uses the public [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77).

Banking77 contains:
- 13,083 customer queries.
- 77 intent categories.
- Official training and test splits.

For controlled experimentation, ten intents were selected:

**Majority intents**
- `activate_my_card`
- `apple_pay_or_google_pay`
- `age_limit`
- `country_support`
- `edit_personal_details`

**Minority intents**
- `cash_withdrawal_not_recognised`
- `transfer_timing`
- `verify_source_of_funds`
- `lost_or_stolen_phone`
- `automatic_top_up`

Each minority class was reduced to 15 training examples.

### Data Splitting and Leakage Prevention

The experimental workflow follows this order:

1. Select the ten chosen intents from the official training split.
2. Create a stratified 80% training and 20% validation split.
3. Reduce the minority classes to 15 training examples each.
4. Keep the official test split separate for final evaluation.

The official test data is not used for synthetic generation, filtering or model training.

The Streamlit application also supports user-uploaded CSV files and creates stratified 60% training, 20% validation and 20% test partitions.

## 6. Synthetic Text Generation

RareClass Forge uses `google/flan-t5-base` as its default generator.

The model is used through prompting at inference time. It is not fine-tuned as part of this project.

Instead of asking the model to invent many sentences at once, the system:

1. Selects a real training sentence from a minority class.
2. Selects a writing style from seven available styles.
3. Creates a paraphrasing prompt.
4. Generates four candidate outputs per prompt.
5. Repeats the process for up to six rounds, depending on the number of accepted samples.

Some supported styles include:
- Casual, like texting.
- Polite and formal.
- Asking as a question.
- Expressing urgency.
- Brief wording.

This approach encourages variation while keeping the generated sentence connected to an actual training example.

## 7. Synthetic Data Validation

Generated sentences are passed through multiple checks before being accepted.

### A. Text Quality and Leakage Checks
- Removes unnecessary formatting and extra spaces.
- Rejects outputs containing echoed instructions or label names.
- Rejects URLs and unsuitable sentence lengths.
- Checks for repeated words and low-quality text.

### B. Vocabulary and Similarity Checks
- Checks whether generated text shares meaningful vocabulary with its assigned class.
- Detects exact and near-duplicate sentences.
- Uses word-overlap and character-level similarity checks.

### C. TF-IDF Similarity Validation
- Checks generated sentences against existing data.
- Detects highly similar samples using TF-IDF cosine similarity.
- Records validation decisions.

### D. Embedding-Centroid Semantic Screening

The project uses `all-MiniLM-L6-v2` to represent sentences as numerical embeddings.

The embeddings of real training examples are averaged to form a centroid for each class.

A generated sentence must:
- Have a similarity of at least 0.30 with its assigned class centroid.
- Be closer to its assigned class centroid than the nearest competing class centroid by a margin of at least 0.02.

The filter is fitted using training data only.

**Note:** These are screening heuristics. Passing the filters does not guarantee that every generated sentence has the correct semantic label.

## 8. Experimental Methodology

All experimental conditions use the same classifier:

**TF-IDF (unigrams and bigrams) + Logistic Regression**

This keeps the classifier consistent so that differences can be studied in relation to the training data.

Four main conditions are compared:

| Condition | Method |
|---|---|
| A | Original imbalanced training data |
| B | Class-weighted Logistic Regression |
| C | Random oversampling |
| D | FLAN-T5 synthetic data augmentation |

For synthetic augmentation, three quantities are evaluated:

- 50% of the minority-class training size.
- 100% of the minority-class training size.
- 200% of the minority-class training size.

Template fallback is disabled in the Banking77 experiments so that the augmentation condition uses model-generated outputs.

Experiments are configured for five random seeds:

`17, 42, 73, 101, 202`

Results are summarised using mean and standard deviation across seeds.

## 9. Experimental Results

The following results are reported in the project report for the selected ten Banking77 intents.

### Performance Comparison

| Method | Accuracy | Macro-F1 | Weighted-F1 | Minority Macro-F1 |
|---|---:|---:|---:|---:|
| Original | 0.7280 | 0.6978 | 0.6978 | 0.6022 |
| Class-weighted | 0.9670 | 0.9664 | 0.9664 | 0.9560 |
| Random Oversampling | **0.9705** | **0.9701** | **0.9701** | **0.9604** |
| AI Augmentation 50% | 0.8405 | 0.8313 | 0.8313 | 0.7959 |
| AI Augmentation 100% | 0.8885 | 0.8845 | 0.8845 | 0.8650 |
| AI Augmentation 200% | 0.9440 | 0.9430 | 0.9430 | 0.9322 |

### Key Observations

1. The original imbalanced model performs substantially worse on minority classes.
2. Class weighting and random oversampling provide strong improvements without generating additional text.
3. Synthetic augmentation improves as the quantity of accepted generated data increases.
4. The 200% augmentation setting performs considerably better than the 50% and 100% settings.
5. Random oversampling achieves the highest reported minority macro-F1.

The results show that synthetic augmentation can help address class imbalance, but it does not automatically outperform traditional balancing methods.

The quality, diversity and relevance of generated samples remain important factors.

### Evaluation Metrics

- **Accuracy:** Percentage of correctly classified test examples.
- **Macro-F1:** Average F1 score across all classes, giving equal importance to each class.
- **Weighted-F1:** Average F1 score weighted by the number of examples in each class.
- **Minority Macro-F1:** Average F1 score across the five selected minority classes.

## 10. Streamlit Application

The project includes an interactive Streamlit application that allows users to run the pipeline using their own CSV datasets.

The application follows four main steps:

1. **Dataset Overview:** Upload a CSV, select text and label columns, and inspect the dataset and class distribution.
2. **Synthetic Generation:** Configure generation settings and generate additional samples for minority classes.
3. **Validation:** Inspect accepted and rejected samples, along with rejection reasons, and download accepted synthetic data.
4. **Evaluation:** Compare the classifier trained on original data with the classifier trained on augmented data.

The included demonstration dataset is:

`data/sample/campus_intents.csv`

## 11. Project Structure

```text
RareClass-Forge/
│
├── app.py
├── config.py
├── analysis.py
├── data_loader.py
├── banking77.py
├── prompts.py
├── generator.py
├── textfilters.py
├── validator.py
├── semantic_filter.py
├── augmenter.py
├── evaluator.py
├── experiment_runner.py
├── run_banking77.py
│
├── llm/
│   ├── model.py
│   └── client.py
│
├── data/
│   └── sample/
│       └── campus_intents.csv
│
├── tests/
│   ├── test_core.py
│   └── test_banking77.py
│
├── outputs/
│
├── requirements.txt
├── README.md
├── DATASET_NOTICE.md
└── THIRD_PARTY_NOTICES.md
```

**Note:** The `outputs/` directory is populated when experiments are executed. The exact generated files depend on the experiment configuration.

## 12. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- Git.
- Internet connection for the initial installation and model/dataset downloads.
- Sufficient memory and storage for the pretrained models.

### Step 1: Clone the Repository

```bash
git clone https://github.com/kaurroopak/RareClass-Forge.git
cd RareClass-Forge
```

### Step 2: Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the installed PyTorch version does not match your system's CPU or CUDA configuration, install the appropriate version using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## 13. Running the Project

### A. Launch the Streamlit Application

```bash
streamlit run app.py
```

The application opens in your browser.

The first model download may take some time. CPU generation is supported, although it can be slower than GPU generation.

### B. Run Banking77 Experiments

The experimental launcher is:

```bash
python run_banking77.py
```

The initial run prepares the dataset and generates a small pilot for manual inspection.

Review the generated pilot before running the complete experiments.

To run the full experiments:

1. Open `run_banking77.py`.
2. Set:

```python
RUN_FULL_EXPERIMENTS = True
```

3. Run the launcher again:

```bash
python run_banking77.py
```

The experiments use the configured random seeds and augmentation ratios.

### C. Run Automated Tests

```bash
pytest -q
```

The project includes nine automated tests covering important components such as filtering, duplicate checks, data splitting, oversampling and generation safeguards.

## 14. Experiment Output Files

The Banking77 experimental workflow saves its outputs under:

`outputs/banking77/`

Important output files include:

| File | Description |
|---|---|
| `run_metrics.csv` | Metrics for each seed and experimental condition |
| `per_class_metrics.csv` | Precision, recall and F1 for individual classes |
| `mean_std_summary.csv` | Mean and standard deviation across runs |
| `synthetic_semantic_audit.csv` | Semantic filtering decisions and scores |
| `manual_review_sample.csv` | Sample of generated sentences for manual inspection |
| `generation_pilot.csv` | Initial generation pilot |

The experiment also saves copies of the training and validation partitions used for each seed.

## 15. Limitations

- FLAN-T5 may generate repetitive, irrelevant or incorrectly labelled sentences.
- Similarity and embedding-centroid filters are heuristics and cannot guarantee semantic correctness.
- Generation can be slow on CPU-only machines.
- The experimental evaluation focuses on ten selected Banking77 intents rather than all 77.
- The classifier uses TF-IDF and Logistic Regression rather than larger neural architectures.
- The project focuses on English, single-label intent classification.

## 16. Future Improvements

Potential future improvements include:

- Fine-tuning FLAN-T5 on real minority-class examples.
- Exploring FLAN-T5-large or other suitable generation models.
- Replacing the centroid screen with a stronger label-consistency classifier.
- Conducting larger manual quality audits.
- Extending experiments to all 77 Banking77 intents.
- Evaluating stronger classification models.

## 17. Team Members

**Project:** RareClass Forge  
**Course:** UCS748 – Generative AI  
**Semester:** 7  
**Department:** Computer Science Engineering  
**Institution:** Thapar Institute of Engineering and Technology  
**Faculty Guide:** Dr. Abhishek Kataria

| Team Member | Roll Number |
|---|---|
| Roopakjeet Kaur | 102497013 |
| Nikita | 102317245 |
| Ritu Patel | 102367005 |
| Janhvi | 102317192 |

## 18. References and Acknowledgements

1. Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, Banking77 dataset, 2020.
2. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, 2020.
3. Chung et al., *Scaling Instruction-Finetuned Language Models*, 2022.
4. Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, 2019.
5. Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
6. Scikit-learn documentation: https://scikit-learn.org/
7. Streamlit documentation: https://docs.streamlit.io
8. Banking77 dataset: https://huggingface.co/datasets/PolyAI/banking77

Banking77 is distributed under the CC BY 4.0 licence. FLAN-T5 and all-MiniLM-L6-v2 are distributed under their respective model licences. Refer to `DATASET_NOTICE.md` and `THIRD_PARTY_NOTICES.md` for additional details.

---

**RareClass Forge – Generating, validating and evaluating synthetic data for better low-resource intent classification.**