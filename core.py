
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import EVALUATION_SPLITS, MODELS, POSITIONS, QUESTION, SEED, SPLITS, SYSTEM_INSTRUCTION, TRAIN_SIZE


def write_json(path, value) -> None:
    """Write a JSON-ready value as indented JSON with sorted dictionary keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def split_corr2cause_input(text: str) -> tuple[str, str]:
    """Separate the evidence from the causal claim at the first marker."""
    premise, hypothesis = text.split("Hypothesis:", 1)
    return premise.strip().removeprefix("Premise:").strip(), hypothesis.strip()


def dataset_split_frame(rows: pd.DataFrame, split: str) -> pd.DataFrame:
    """Put each split in the same format, with one row per benchmark question."""
    frame = rows[["input", "label", "template", "num_variables"]].copy()
    frame["split"] = split
    frame["label"] = frame["label"].astype(int)
    premises, hypotheses, row_ids, answers = [], [], [], []
    answer_text = {0: "No", 1: "Yes"}
    for row_number, row in enumerate(frame.itertuples(index=False)):
        premise, hypothesis = split_corr2cause_input(row.input)
        premises.append(premise)
        hypotheses.append(hypothesis)
        row_ids.append(f"{split}-{row_number}")
        answers.append(answer_text[row.label])
    frame["premise"] = premises
    frame["hypothesis"] = hypotheses
    frame["row_id"] = row_ids
    frame["answer_text"] = answers
    return frame


def balanced_training_sample(train: pd.DataFrame, size: int, seed: int, templates) -> pd.DataFrame:
    """Draw equal numbers of Yes and No labels across the retained relations."""
    per_label = size // 2
    base = per_label // len(templates)
    remainder = per_label % len(templates)
    pieces, quotas = [], {}
    for label in (0, 1):
        for index, template in enumerate(templates):
            quota = base
            if index < remainder:
                quota += 1
            cell = train[(train["label"] == label) & (train["template"] == template)]
            pieces.append(cell.sample(n=quota, random_state=seed, replace=False))
            quotas[f"label={label}|template={template}"] = quota
    sampled = pd.concat(pieces, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sampled.attrs["quotas"] = quotas
    return sampled


def prepare_corr2cause(dataset, *, train_size: int = TRAIN_SIZE, seed: int = SEED):
    """Return the selected rows and an audit of what was filtered or sampled."""
    before, dedup, duplicates = {}, {}, {}
    for split in SPLITS:
        frame = dataset_split_frame(dataset[split], split)
        before[split] = len(frame)
        dedup[split] = frame.drop_duplicates("input", keep="first").reset_index(drop=True)
        duplicates[split] = len(frame) - len(dedup[split])

    heldout_inputs = set(dedup["validation"]["input"]).union(dedup["test"]["input"])
    train_overlap = dedup["train"]["input"].isin(heldout_inputs)
    pool = dedup["train"][~train_overlap].copy()
    overlap_removed = len(dedup["train"]) - len(pool)
    all_templates = sorted(pool["template"].unique())
    supported, excluded = [], []
    for template in all_templates:
        labels = set(pool.loc[pool["template"] == template, "label"])
        if 0 in labels and 1 in labels:
            supported.append(template)
        else:
            excluded.append(template)

    eligible_train = pool[pool["template"].isin(supported)]
    sampled = balanced_training_sample(eligible_train, train_size, seed, supported)
    quotas = dict(sampled.attrs["quotas"])
    selected_parts = {"train": sampled}
    for split in EVALUATION_SPLITS:
        frame = dedup[split]
        selected_parts[split] = frame[frame["template"].isin(supported)].copy()

    premises, selected_counts = {}, {}
    for split, frame in selected_parts.items():
        frame["split_row"] = np.arange(len(frame), dtype=int)
        premises[split] = set(frame["premise"])
        selected_counts[split] = len(frame)
    overlap = {}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = premises[first].intersection(premises[second])
        overlap[f"{first}|{second}"] = len(shared)
    selected = pd.concat(list(selected_parts.values()), ignore_index=True)
    audit = {
        "seed": seed,
        "requested_train_size": train_size,
        "raw_split_counts": before,
        "within_split_duplicates_removed": duplicates,
        "train_exact_heldout_overlaps_removed": int(overlap_removed),
        "source_templates": all_templates,
        "supported_analysis_templates": supported,
        "excluded_templates_missing_training_label_support": excluded,
        "training_quotas": quotas,
        "selected_split_counts": selected_counts,
        "same_premise_overlap_counts": overlap,
    }
    return selected, audit


def render_prompt(tokenizer, official_input: str) -> dict:
    """Apply the model's chat template and locate the three tokens to probe."""
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": f"{official_input}\n\n{QUESTION}"},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_start = rendered.index(official_input)
    pre_char = input_start + official_input.index("Hypothesis:")
    while pre_char > input_start and rendered[pre_char - 1].isspace():
        pre_char -= 1
    post_char = input_start + len(official_input.rstrip())

    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]

    def last_token_before(boundary: int) -> int:
        candidates = []
        for token_index, (start, end) in enumerate(offsets):
            if end > start and end <= boundary:
                candidates.append(token_index)
        return candidates[-1]

    positions = {
        "pre_hypothesis": last_token_before(pre_char),
        "post_hypothesis": last_token_before(post_char),
        "decision": len(encoded["input_ids"]) - 1,
    }
    return {
        "rendered_text": rendered,
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
        "positions": positions,
        "character_boundaries": {"pre_hypothesis": pre_char, "post_hypothesis": post_char, "decision": len(rendered)},
    }


def single_token_answer_ids(tokenizer, rendered_prompt: str) -> dict:
    """Find Yes/No as continuations of a real prompt with its chat template."""
    base = tokenizer(rendered_prompt, add_special_tokens=False)["input_ids"]
    answer_ids = {}
    for answer in ("Yes", "No"):
        combined = tokenizer(rendered_prompt + answer, add_special_tokens=False)["input_ids"]
        token_id, = combined[len(base):]
        answer_ids[answer.lower()] = int(token_id)
    return answer_ids


def linear_classifier(seed=SEED):
    """Use the same L2 logistic regression for probes, TF-IDF and shuffled labels."""
    return LogisticRegression(C=1.0, penalty="l2", solver="liblinear", max_iter=2000, random_state=seed)


def fit_probe(train_states, train_labels, evaluation_states, *, seed: int = SEED):
    """Learn a linear readout of gold Yes/No labels from full hidden vectors."""
    x_train = np.asarray(train_states, dtype=np.float32)
    y_train = np.asarray(train_labels, dtype=int)
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(x_train)
    classifier = linear_classifier(seed).fit(scaled_train, y_train)
    probabilities, features = {}, {"train": scaled_train}
    for split, states in evaluation_states.items():
        matrix = np.asarray(states, dtype=np.float32)
        features[split] = scaler.transform(matrix)
        probabilities[split] = classifier.predict_proba(features[split])[:, 1]
    return probabilities, {"scaler": scaler, "classifier": classifier, "features": features}


def fit_text_control(train_text, train_labels, evaluation_text, *, seed: int = SEED) -> dict:
    """Fit a text-only baseline and return one Yes probability per held-out row."""
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000,
                                 sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    features = vectorizer.fit_transform(list(train_text))
    classifier = linear_classifier(seed).fit(features, np.asarray(train_labels, dtype=int))
    probabilities = {}
    for split, texts in evaluation_text.items():
        features = vectorizer.transform(list(texts))
        probabilities[split] = classifier.predict_proba(features)[:, 1]
    return probabilities


def load_frozen_artifacts(artifact_root, model_keys=MODELS):
    """Read the rows, responses and activation matrices written by extraction."""
    root = Path(artifact_root)
    rows = pd.read_parquet(root / "selected_rows.parquet")
    rows_by_split = {}
    for split in SPLITS:
        part = rows[rows["split"] == split]
        rows_by_split[split] = part.sort_values("split_row").reset_index(drop=True)

    model_artifacts = {}
    for model_key in model_keys:
        folder = root / model_key
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        responses = pd.read_parquet(folder / "responses.parquet")
        files = manifest["activation_files"]
        by_split, states = {}, {}
        for split in SPLITS:
            part = responses[responses["split"] == split]
            by_split[split] = part.sort_values("activation_row").reset_index(drop=True)
            for position in POSITIONS:
                filename = files[f"{split}_{position}"]["path"]
                states[split, position] = np.load(folder / filename, allow_pickle=False, mmap_mode="r")
        model_artifacts[model_key] = {"manifest": manifest, "responses": by_split, "states": states}
    return rows_by_split, model_artifacts
