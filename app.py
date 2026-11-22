import streamlit as st
import pandas as pd
from pathlib import Path
from config import DEFAULT_TEXT_COLUMN, DEFAULT_LABEL_COLUMN, RANDOM_STATE, DEFAULT_MODEL_NAME, MODEL_CHOICES
from data_loader import prepare_dataset
from analysis import class_summary, identify_rare_classes
from generator import SyntheticGenerator
from validator import validate_synthetic
from augmenter import build_augmented_training_data
from evaluator import compare_models

st.set_page_config(page_title="RareClass Forge", page_icon="🧪", layout="wide")
st.title("🧪 RareClass Forge")
st.caption("Prompt-guided synthetic text generation and data augmentation for low-resource intent classification")

with st.sidebar:
    st.header("Configuration")
    model_name = st.selectbox("Generation model", MODEL_CHOICES, index=MODEL_CHOICES.index(DEFAULT_MODEL_NAME))
    use_fallback = st.checkbox("Template fallback if the model under-delivers", value=True)
    rare_threshold = st.slider("Rare-class threshold (minimum training examples)", 2, 100, 20)
    samples_per_class = st.slider("Synthetic samples per rare class", 1, 50, 10)
    similarity_threshold = st.slider("Near-duplicate similarity threshold", 0.70, 0.99, 0.92, 0.01)
    use_generator = st.checkbox("Generate with FLAN-T5 (downloads model on first use; GPU used automatically if available)", value=False)

uploaded = st.file_uploader("Upload a CSV with text and intent-label columns", type=["csv"])
sample_path = Path("data/sample/campus_intents.csv")
if uploaded:
    raw = pd.read_csv(uploaded)
else:
    raw = pd.read_csv(sample_path)
    st.info("Showing the included campus-service demo dataset. Upload your own CSV to use another dataset.")

if raw.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    text_col = st.selectbox("Text column", raw.columns, index=list(raw.columns).index(DEFAULT_TEXT_COLUMN) if DEFAULT_TEXT_COLUMN in raw.columns else 0)
with c2:
    label_col = st.selectbox("Label column", raw.columns, index=list(raw.columns).index(DEFAULT_LABEL_COLUMN) if DEFAULT_LABEL_COLUMN in raw.columns else min(1, len(raw.columns)-1))

try:
    split = prepare_dataset(raw, text_col, label_col, random_state=RANDOM_STATE)
except Exception as exc:
    st.error(str(exc))
    st.stop()

train_df, val_df, test_df = split["train"], split["validation"], split["test"]
summary = class_summary(train_df)
rare = identify_rare_classes(train_df, rare_threshold)

st.subheader("1. Dataset overview")
a,b,c = st.columns(3)
a.metric("Total valid examples", len(train_df)+len(val_df)+len(test_df))
b.metric("Intent classes", raw[label_col].nunique())
c.metric("Rare classes in training", len(rare))
st.dataframe(summary, use_container_width=True, hide_index=True)
st.bar_chart(summary.set_index("label")[["count"]])

st.subheader("2. Generate synthetic examples")
st.write("Rare classes:", ", ".join(map(str, rare)) if rare else "None detected with the current threshold.")
synthetic = pd.DataFrame(columns=["text", "label", "source"])
if st.button("Generate synthetic data", type="primary", disabled=not use_generator or not rare):
    with st.spinner("Loading FLAN-T5 and generating examples. The first run may take time..."):
        try:
            generator = SyntheticGenerator(model_name=model_name, use_fallback=use_fallback)
            synthetic = generator.generate_for_classes(train_df, rare, samples_per_class)
            st.session_state["synthetic"] = synthetic
            st.session_state["gen_report"] = generator.last_report
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
if "synthetic" in st.session_state:
    synthetic = st.session_state["synthetic"]
    st.success(f"Generated {len(synthetic)} candidate examples.")
    if "gen_report" in st.session_state:
        st.caption("Per-class generation report (model vs. template-fallback examples)")
        st.dataframe(st.session_state["gen_report"], use_container_width=True, hide_index=True)
    st.dataframe(synthetic, use_container_width=True, hide_index=True)
elif not use_generator:
    st.info("Enable FLAN-T5 generation in the sidebar, then click Generate synthetic data. You can run the baseline evaluation without downloading a model.")

st.subheader("3. Validate and augment")
if not synthetic.empty:
    accepted, rejected, report = validate_synthetic(
        synthetic, train_df, val_df, test_df, similarity_threshold=similarity_threshold
    )
    x,y,z = st.columns(3)
    x.metric("Accepted", len(accepted))
    y.metric("Rejected", len(rejected))
    z.metric("Acceptance rate", f"{100*len(accepted)/max(1,len(synthetic)):.1f}%")
    st.dataframe(report, use_container_width=True, hide_index=True)
    st.session_state["accepted"] = accepted
    st.download_button("Download accepted synthetic examples", accepted.to_csv(index=False), "accepted_synthetic.csv", "text/csv")
else:
    accepted = pd.DataFrame(columns=["text", "label", "source"])

st.subheader("4. Evaluate classification performance")
if st.button("Run baseline vs augmented evaluation"):
    accepted = st.session_state.get("accepted", pd.DataFrame(columns=["text","label","source"]))
    augmented = build_augmented_training_data(train_df, accepted)
    with st.spinner("Training TF-IDF + Logistic Regression models..."):
        results, details = compare_models(train_df, augmented, test_df)
    st.session_state["results"] = results
    st.session_state["details"] = details

if "results" in st.session_state:
    st.dataframe(st.session_state["results"], use_container_width=True, hide_index=True)
    st.bar_chart(st.session_state["results"].set_index("experiment")[["accuracy", "macro_f1"]])
    st.caption("Both experiments use the same untouched test set. Synthetic examples are added only to the training data.")
    st.download_button("Download evaluation results", st.session_state["results"].to_csv(index=False), "evaluation_results.csv", "text/csv")

with st.expander("Methodology and limitations"):
    st.markdown("""
    - The data is split before synthetic generation. Only the training partition is used to condition generation.
    - The validation partition is used for development checks; the test partition is held out for final comparison.
    - Duplicate and similarity filters are heuristics, not proof of semantic correctness.
    - FLAN-T5 is used for prompted paraphrasing of real training examples; the generator is not fine-tuned. Template-fallback examples (if any) are lexical wrappers, not model output.
    - Synthetic augmentation may improve or reduce performance. Report the measured result honestly.
    """)
