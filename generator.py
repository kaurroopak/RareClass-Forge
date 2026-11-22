import random
import pandas as pd
from config import (DEFAULT_MODEL_NAME, MAX_NEW_TOKENS, GENERATION_TEMPERATURE, TOP_P,
                    SEQUENCES_PER_PROMPT, MAX_ROUNDS, RANDOM_STATE)
from prompts import STYLES, build_paraphrase_prompt
from textfilters import clean_line, leakage_reason, similarity, content_words, norm

NEAR_DUP = 0.80  # reject candidates this similar to any real or already-accepted text

_PREFIX = ["Hi, ", "Hello, ", "Excuse me, ", "Hey, ", "Good morning, ", "Quick question: ", "Urgent: ",
           "Sorry to bother you, but ", "Can someone help? "]
_SUFFIX = [" Please help.", " Could you look into it?", " It has been like this since yesterday.",
           " Thanks in advance.", " Any update would be appreciated.", " I need this sorted today.",
           " What should I do?"]


def _template_variants(text, rng):
    """Deterministic fallback: wrap a real example in a conversational frame (low diversity)."""
    base = text.strip().rstrip(".?!")
    base = base[0].lower() + base[1:] if base and not base[:2].isupper() else base
    out = []
    for p in _PREFIX:
        for s in _SUFFIX:
            out.append(f"{p}{base}.{s}")
    rng.shuffle(out)
    return out


class SyntheticGenerator:
    def __init__(self, model_name=DEFAULT_MODEL_NAME, llm=None, use_fallback=True, seed=RANDOM_STATE):
        if llm is None:
            from llm.client import LocalLLM  # lazy: keeps tests/imports light
            llm = LocalLLM(model_name)
        self.llm = llm
        self.use_fallback = use_fallback
        self.seed = seed
        self.last_report = pd.DataFrame()

    def _accept(self, text, label, source_text, vocab, reference, accepted):
        if leakage_reason(text, label):
            return False
        if not (content_words(text) & vocab):  # drifted off-topic
            return False
        if any(similarity(text, r) >= NEAR_DUP for r in reference):
            return False
        if any(similarity(text, a) >= NEAR_DUP for a in accepted):
            return False
        return True

    def generate_for_classes(self, train_df, labels, samples_per_class, progress=None):
        rng = random.Random(self.seed)
        rows, report = [], []
        labels = list(labels)
        for li, label in enumerate(labels):
            examples = list(dict.fromkeys(train_df.loc[train_df.label == label, "text"].astype(str).str.strip()))
            examples = [e for e in examples if e]
            if not examples:
                continue
            vocab = set().union(*[content_words(e) for e in examples])
            reference = list(examples)
            accepted, model_n, rejected_n = [], 0, 0
            for rnd in range(MAX_ROUNDS):
                if len(accepted) >= samples_per_class:
                    break
                need = samples_per_class - len(accepted)
                n_prompts = max(2, min(len(examples) * 2, need))
                batch = []
                for _ in range(n_prompts):
                    src = rng.choice(examples)
                    batch.append((src, build_paraphrase_prompt(src, rng.choice(STYLES))))
                for src, prompt in batch:
                    try:
                        outs = self.llm.generate(prompt, num_return_sequences=SEQUENCES_PER_PROMPT,
                                                 max_new_tokens=MAX_NEW_TOKENS,
                                                 temperature=GENERATION_TEMPERATURE, top_p=TOP_P,
                                                 seed=self.seed + rnd * 1000 + len(accepted))
                    except TypeError:
                        outs = self.llm.generate(prompt, num_return_sequences=SEQUENCES_PER_PROMPT)
                    for o in outs:
                        t = clean_line(o)
                        if not t:
                            continue
                        if self._accept(t, label, src, vocab, reference, accepted):
                            accepted.append(t)
                            model_n += 1
                            if len(accepted) >= samples_per_class:
                                break
                        else:
                            rejected_n += 1
                    if len(accepted) >= samples_per_class:
                        break
            fallback_n = 0
            if self.use_fallback and len(accepted) < samples_per_class:
                for src in rng.sample(examples, len(examples)):
                    for t in _template_variants(src, rng):
                        if len(accepted) >= samples_per_class:
                            break
                        if not any(similarity(t, a) >= 0.9 for a in accepted):
                            accepted.append(t)
                            fallback_n += 1
                    if len(accepted) >= samples_per_class:
                        break
            for t in accepted:
                rows.append({"text": t, "label": str(label), "source": "synthetic"})
            report.append({"label": str(label), "requested": samples_per_class, "model_generated": model_n,
                           "template_fallback": fallback_n, "model_candidates_filtered": rejected_n})
            if progress:
                progress((li + 1) / len(labels), str(label))
        self.last_report = pd.DataFrame(report)
        df = pd.DataFrame(rows, columns=["text", "label", "source"])
        return df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
