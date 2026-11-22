from llm.model import FLANT5Model


class LocalLLM:
    """Thin wrapper around the locally loaded FLAN-T5 model (CPU by default, GPU if present)."""

    def __init__(self, model_name="google/flan-t5-base", device=None):
        self.model_name = model_name
        self.backend = FLANT5Model(model_name, device=device)

    def generate(self, prompt, **kwargs):
        return self.backend.generate(prompt, **kwargs)
