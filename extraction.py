
import argparse
import getpass
import json
import os
import platform
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    BATCH_SIZE, DATASET_ID, DATASET_REVISION, MAX_TOKENS, MODELS,
    MODEL_SPECS, POSITIONS, SEED, SPLITS,
)
from core import prepare_corr2cause, render_prompt, single_token_answer_ids, write_json


torch = transformers = None
try:
    import torch
    import transformers
except ModuleNotFoundError as error:
    if error.name not in ("torch", "transformers"):
        raise


def load_model_and_tokenizer(model_id: str, revision: str, token=None):
    """Return (model, fast_tokenizer) for an exact model commit. Requires a BF16-capable CUDA GPU."""

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, revision=revision, token=token, use_fast=True, padding_side="right",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, token=token, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model.eval()
    return model, tokenizer


def extract_batch(model, tokenizer, prepared_items, answer_ids):
    """Return one [batch, hidden width] array per position and one record per prompt."""
    prompts = []
    for item in prepared_items:
        prompts.append({"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]})
    padded = tokenizer.pad(prompts, padding=True, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    input_ids = padded["input_ids"].to(device)
    attention_mask = padded["attention_mask"].to(device)
    with torch.inference_mode():
        output = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
        gathered = {}
        for position in POSITIONS:
            vectors = []
            for i, item in enumerate(prepared_items):
                token_index = item["positions"][position]
                vectors.append(hidden[i, token_index])
            gathered[position] = torch.stack(vectors)
        logits = model.lm_head(gathered["decision"]).float()
        binary = logits[:, [answer_ids["yes"], answer_ids["no"]]]
        yes_probability = torch.softmax(binary, dim=-1)[:, 0].cpu().numpy()
    states = {}
    for position in POSITIONS:
        states[position] = gathered[position].float().cpu().numpy().astype(np.float16)
    records = []
    for i, item in enumerate(prepared_items):
        records.append({
            "row_id": item["row_id"],
            "yes_probability": float(yes_probability[i]),
        })
    return states, records


def run_model(model_key, study_rows, output_dir, *, batch_size=BATCH_SIZE, token=None):
    """Extract states + behavior for every selected row with one model; write arrays, manifest, COMPLETE."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new empty extraction directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPECS[model_key]
    model_id, revision = spec["model_id"], spec["model_revision"]
    if torch is not None:
        torch.manual_seed(SEED)
    model, tokenizer = load_model_and_tokenizer(model_id, revision, token)

    prepared, longest = {}, 0
    expected_ids = []
    for split in SPLITS:
        part = study_rows[study_rows["split"] == split].sort_values("split_row")
        expected_ids.extend(part["row_id"])
        items = []
        for row in part.itertuples(index=False):
            item = render_prompt(tokenizer, row.input)
            item["row_id"] = row.row_id
            longest = max(longest, len(item["input_ids"]))
            items.append(item)
        prepared[split] = items
    if longest > MAX_TOKENS:
        raise ValueError(f"longest prompt has {longest} tokens; no truncation allowed")
    answer_ids = single_token_answer_ids(tokenizer, prepared["train"][0]["rendered_text"])

    activation_files, records = {}, []
    for split in SPLITS:
        chunks = {p: [] for p in POSITIONS}
        items = prepared[split]
        for start in range(0, len(items), batch_size):
            states, batch_records = extract_batch(model, tokenizer, items[start:start + batch_size], answer_ids)
            for p in POSITIONS:
                chunks[p].append(states[p])
            for k, rec in enumerate(batch_records):
                rec.update(split=split, activation_row=start + k)
                records.append(rec)
        for p in POSITIONS:
            matrix = np.concatenate(chunks[p], axis=0)
            path = output_dir / f"{split}_{p}.npy"
            np.save(path, matrix, allow_pickle=False)
            activation_files[f"{split}_{p}"] = {"path": path.name, "shape": list(matrix.shape)}

    responses = pd.DataFrame(records)
    if responses["row_id"].tolist() != expected_ids:
        raise ValueError("Responses must follow the selected row order")
    responses.to_parquet(output_dir / "responses.parquet", index=False)

    manifest = {
        "model_key": model_key, "model_id": model_id, "model_revision": revision,
        "dataset_revision": DATASET_REVISION,
        "seed": SEED,
        "activation_files": activation_files, "positions": list(POSITIONS),
        "dtype": "bfloat16", "saved_activation_dtype": "float16", "batch_size": batch_size,
        "maximum_prompt_tokens": longest, "hidden_size": int(model.config.hidden_size),
        "answer_token_ids": answer_ids,
        "torch_version": torch.__version__, "python_version": platform.python_version(),
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "COMPLETE.json", {"status": "complete"})
    return manifest


def _read_dataset(raw_dir, staging_dir, *, download):
    """Get the pinned CSV splits. The upstream dev.csv is our validation split."""
    files = {"train": "train.csv", "validation": "dev.csv", "test": "test.csv"}
    if download:
        raw_dir.mkdir(parents=True, exist_ok=True)
        base = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}"
        for name in files.values():
            path = raw_dir / name
            if not path.exists():
                partial = staging_dir / name
                urllib.request.urlretrieve(f"{base}/{name}", partial)
                partial.replace(path)
    dataset = {}
    for split, name in files.items():
        dataset[split] = pd.read_csv(raw_dir / name)
    return dataset


def freeze_rows(artifact_root, *, dataset_dir=None, frozen_rows=None):
    """Give both models the same saved row selection before any GPU work."""
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    rows_path = root / "selected_rows.parquet"
    audit_path = root / "dataset_audit.json"
    if rows_path.exists():
        if dataset_dir is not None or frozen_rows is not None:
            raise FileExistsError("Use a new artifact directory to select rows from a different source")
        return pd.read_parquet(rows_path)

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        staged = staging / rows_path.name
        if frozen_rows is not None:
            source = Path(frozen_rows)
            audit = json.loads((source / audit_path.name).read_text(encoding="utf-8"))
            audit.pop("selected_rows_sha256", None)
            shutil.copyfile(source / rows_path.name, staged)
        else:
            raw = Path(dataset_dir) if dataset_dir is not None else root.parent / "corr2cause"
            dataset = _read_dataset(raw, staging, download=dataset_dir is None)
            selected, audit = prepare_corr2cause(dataset)
            audit.update(dataset_id=DATASET_ID, dataset_revision=DATASET_REVISION)
            selected.to_parquet(staged, index=False)
        staged_audit = staging / audit_path.name
        write_json(staged_audit, audit)
        staged_audit.replace(audit_path)
        staged.replace(rows_path)
    return pd.read_parquet(rows_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--dataset-dir", type=Path, help="Local train.csv, dev.csv and test.csv")
    sources.add_argument("--frozen-rows", type=Path, help="Existing selected_rows.parquet and dataset_audit.json")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze rows without loading a model")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    rows = freeze_rows(args.artifact_root, dataset_dir=args.dataset_dir, frozen_rows=args.frozen_rows)
    print("Selected rows:", rows["split"].value_counts().to_dict(), flush=True)
    if args.prepare_only:
        return

    token = os.environ.get("HF_TOKEN")
    for model_key in dict.fromkeys(args.models):
        destination = args.artifact_root / model_key
        if (destination / "COMPLETE.json").is_file():
            print(f"{model_key}: reusing saved extraction", flush=True)
            continue
        if destination.exists():
            raise FileExistsError(f"Incomplete output already exists: {destination}")
        if model_key == "llama" and not token:
            token = getpass.getpass("Hugging Face token for gated Llama weights: ")
        print(f"{model_key}: extracting", flush=True)
        with tempfile.TemporaryDirectory(prefix=f".{model_key}-", dir=args.artifact_root) as tmp:
            run_model(model_key, rows, tmp, batch_size=args.batch_size, token=token)
            Path(tmp).rename(destination)
        print(f"{model_key}: saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
