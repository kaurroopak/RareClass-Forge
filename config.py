RANDOM_STATE = 42
DEFAULT_TEXT_COLUMN = "text"
DEFAULT_LABEL_COLUMN = "label"

# flan-t5-base (~250M params) is the recommended default: runs on CPU, far better
# at paraphrasing than -small. Use "google/flan-t5-small" for a very fast, weaker run,
# or "google/flan-t5-large" (~780M) if you have a GPU / plenty of RAM.
DEFAULT_MODEL_NAME = "google/flan-t5-base"
MODEL_CHOICES = ["google/flan-t5-base", "google/flan-t5-small", "google/flan-t5-large"]

MAX_INPUT_LENGTH = 128
MAX_NEW_TOKENS = 40
GENERATION_TEMPERATURE = 1.0
TOP_P = 0.95
SEQUENCES_PER_PROMPT = 4
MAX_ROUNDS = 6
