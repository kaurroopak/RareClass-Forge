import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class FLANT5Model:
    """Local FLAN-T5 wrapper. Uses GPU automatically if available, otherwise CPU."""

    def __init__(self, model_name="google/flan-t5-base", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompt, num_return_sequences=1, max_new_tokens=40, temperature=1.0, top_p=0.95,
                 seed=None, **_):
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if seed is not None:
            torch.manual_seed(seed)
        inputs = self.tokenizer(prompts, return_tensors="pt", truncation=True, max_length=128,
                                padding=True).to(self.device)
        out = self.model.generate(
            **inputs, do_sample=True, temperature=temperature, top_p=top_p, top_k=50,
            num_return_sequences=num_return_sequences, max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=3, repetition_penalty=1.2,
        )
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)
