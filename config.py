POSITIONS = ("pre_hypothesis", "post_hypothesis", "decision")
PRIMARY_POSITIONS = ("post_hypothesis",)

SPLITS = ("train", "validation", "test")
EVALUATION_SPLITS = ("validation", "test")
MODELS = ("llama", "qwen")
SYSTEM_INSTRUCTION = (
    "Determine whether the hypothesis is necessarily true from the statistical "
    "relations. Reply only Yes or No."
)
QUESTION = "Question: Is the hypothesis necessarily true?"
SEED = 42
TRAIN_SIZE = 4000
BOOTSTRAPS = 2000
PERMUTATIONS = 30

DATASET_ID = "causal-nlp/corr2cause"
DATASET_REVISION = "42ba12c769e11ff6427c9f52d7db58e3f9bf3e53"

MODEL_SPECS = {
    "llama": {
        "model_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "model_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
    },
    "qwen": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    },
}
BATCH_SIZE = 4
MAX_TOKENS = 4096
