import pandas as pd
from analysis import identify_rare_classes
from augmenter import build_augmented_training_data
from validator import validate_synthetic

def test_rare_class_detection():
    df = pd.DataFrame({"text":["a","b","c"], "label":["common","common","rare"]})
    assert identify_rare_classes(df, min_count=2) == ["rare"]

def test_augmentation_source_marker():
    train = pd.DataFrame({"text":["hello there"],"label":["greet"]})
    syn = pd.DataFrame({"text":["hey there"],"label":["greet"],"source":["synthetic"]})
    out = build_augmented_training_data(train, syn)
    assert len(out) == 2
    assert set(out.source) == {"original","synthetic"}

def test_validator_rejects_duplicate():
    train = pd.DataFrame({"text":["reset my password"],"label":["account"]})
    syn = pd.DataFrame({"text":["reset my password"],"label":["account"]})
    empty = pd.DataFrame({"text":[],"label":[]})
    accepted, rejected, report = validate_synthetic(syn, train)
    assert len(accepted) == 0
    assert len(rejected) == 1


# ---- generation pipeline tests (stub model: no download needed) ----
from generator import SyntheticGenerator
from textfilters import leakage_reason, clean_line


class StubLLM:
    """Mimics bad + good FLAN-T5 outputs."""
    def generate(self, prompt, num_return_sequences=1, **kw):
        good = ["Could you tell me when my class schedule gets published?",
                "My hostel fan has stopped working, can someone repair it?"]
        bad = ["Make a new user message.", "Paraphrase the following message.",
               "the the the the room room room", "- 1. hostel_maintenance", "ok"]
        return (bad + good)[:num_return_sequences + 2][-num_return_sequences:] if kw.get("x") else (bad + good)


def _train():
    return pd.DataFrame({"text": ["My hostel room light is not working", "Please send someone to repair my room fan",
                                   "There is a water leak in my hostel bathroom"],
                         "label": ["hostel_maintenance"] * 3})


def test_leakage_filter():
    for t in ["Make a new user message.", "Paraphrase the following message.", "the the the the room", "hi", "hostel_maintenance issue here"]:
        assert leakage_reason(t, "hostel_maintenance"), t
    assert leakage_reason("My hostel fan stopped working again", "hostel_maintenance") == ""
    assert clean_line('- "Hello there"') == "Hello there"


def test_generator_filters_junk_and_dedupes():
    gen = SyntheticGenerator(llm=StubLLM(), use_fallback=False)
    out = gen.generate_for_classes(_train(), ["hostel_maintenance"], 5)
    assert len(out) >= 1
    assert out.text.is_unique
    assert not out.text.str.contains("Paraphrase|Make a new", regex=True).any()
    assert list(out.columns) == ["text", "label", "source"]


def test_fallback_fills_quota_and_validates():
    class Junk:
        def generate(self, prompt, **kw):
            return ["Make a new user message."] * 4
    gen = SyntheticGenerator(llm=Junk(), use_fallback=True)
    train = _train()
    out = gen.generate_for_classes(train, ["hostel_maintenance"], 8)
    assert len(out) == 8
    empty = pd.DataFrame({"text": [], "label": []})
    acc, rej, rep = validate_synthetic(out, train, similarity_threshold=0.92)
    assert len(acc) >= 4
    assert gen.last_report.loc[0, "template_fallback"] == 8



def test_validator_uses_training_data_only():
    train = pd.DataFrame({
        "text": ["my bank card is not working"],
        "label": ["card_issue"],
    })
    synthetic = pd.DataFrame({
        "text": ["please explain the status of my international transfer"],
        "label": ["transfer_status"],
    })

    accepted, rejected, report = validate_synthetic(
        synthetic, train, similarity_threshold=0.99
    )
    assert len(accepted) == 1
    assert len(rejected) == 0
