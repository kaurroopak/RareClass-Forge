"""Prompts. FLAN-T5 is an instruction-tuned *rewriting* model, so we ask it for one
paraphrase of one real example per call (a task it is good at) instead of asking it to
invent many labelled utterances in one go (which small models answer with instructions)."""

STYLES = [
    "Say it in a casual way, like a student texting.",
    "Say it politely and formally.",
    "Say it as a question.",
    "Say it briefly, in a few words.",
    "Say it with more detail, as a worried student would.",
    "Use different words but keep the same meaning.",
    "Say it as an urgent request for help.",
]


def build_paraphrase_prompt(source_text, style):
    return f"Paraphrase the following message. {style}\n\nMessage: {source_text}\n\nParaphrase:"


def build_intent_prompt(label, examples, n):
    """Backward-compatible helper (older code imported this); returns a paraphrase prompt."""
    return build_paraphrase_prompt(examples[0] if examples else "", STYLES[0])
