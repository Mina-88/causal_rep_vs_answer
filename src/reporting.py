
import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

from config import (
    BOOTSTRAPS, DATASET_REVISION, EVALUATION_SPLITS, MODELS, MODEL_SPECS,
    PERMUTATIONS, POSITIONS, PRIMARY_POSITIONS, SEED,
)
from core import fit_probe, fit_text_control, load_frozen_artifacts, write_json
from diagnostics import permutation_probe_test


def classification_metrics(y_true, probability) -> dict:
    """Score one Yes probability per held-out question against its gold label."""
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(probability, dtype=float)
    prediction = (prob >= 0.5).astype(int)
    return {
        "n": int(len(truth)),
        "n_negative": int((truth == 0).sum()),
        "n_positive": int((truth == 1).sum()),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "auroc": float(roc_auc_score(truth, prob)),
        "confusion_matrix_labels_0_1": confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
    }


def binary_score(metric: str, truth: np.ndarray, probability: np.ndarray) -> float:
    """Evaluate one metric on a bootstrap sample."""
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(truth, probability >= 0.5))
    if metric == "auroc":
        return float(roc_auc_score(truth, probability))
    raise ValueError(f"Unknown bootstrap metric: {metric!r}")


def bootstrap_strata(frame) -> list:
    """Group positional row indices by relation and gold label."""
    indexed = frame.reset_index(drop=True)
    strata = []
    for _, group in indexed.groupby(["template", "label"], sort=True):
        strata.append(group.index.to_numpy())
    return strata


def draw_stratified_indices(strata, rng):
    samples = []
    for indices in strata:
        samples.append(rng.choice(indices, size=len(indices), replace=True))
    return np.concatenate(samples)


def bootstrap_metric(frame, probability, *, metric, repetitions=BOOTSTRAPS, seed=SEED):
    """Estimate a 95% interval around one method's score."""
    return _bootstrap(frame, probability, metric, repetitions, seed)


def paired_bootstrap_metric_difference(frame, first_probability, second_probability, *,
                                       metric, repetitions=BOOTSTRAPS, seed=SEED):
    """Estimate a 95% interval for how much the first method beats the second."""
    return _bootstrap(frame, first_probability, metric, repetitions, seed, second_probability)


def _bootstrap(frame, probability, metric, repetitions, seed, other_probability=None):
    probability = np.asarray(probability, dtype=float)
    if other_probability is not None:
        other_probability = np.asarray(other_probability, dtype=float)
    truth = frame["label"].to_numpy(dtype=int)
    strata = bootstrap_strata(frame)
    rng = np.random.default_rng(seed)

    def score(indices):
        labels = truth[indices]
        result = binary_score(metric, labels, probability[indices])
        if other_probability is not None:
            result -= binary_score(metric, labels, other_probability[indices])
        return result

    draws = []
    for _ in range(repetitions):
        indices = draw_stratified_indices(strata, rng)
        draws.append(score(indices))
    low, high = np.quantile(draws, (0.025, 0.975))
    all_rows = np.arange(len(truth))
    return dict(metric=metric, repetitions=repetitions, estimate=score(all_rows),
                ci_low=float(low), ci_high=float(high))


def analyze_model(model_key, rows_by_split, states, behavior_probability, text_control_probability, *,
                  positions=POSITIONS, primary_positions=PRIMARY_POSITIONS, seed=SEED,
                  bootstraps=BOOTSTRAPS, permutations=0, n_jobs=1) -> dict:
    """Fit one probe per position and compare it with behavior and the text controls."""
    train, test = rows_by_split["train"], rows_by_split["test"]
    behavior_test = behavior_probability["test"]

    def gap(prob, other, metric):
        return paired_bootstrap_metric_difference(test, prob, other, metric=metric, repetitions=bootstraps, seed=seed)

    def evaluate(probabilities):
        results = {}
        for split in EVALUATION_SPLITS:
            labels = rows_by_split[split]["label"]
            results[split] = classification_metrics(labels, probabilities[split])
        results["test"]["bootstrap"] = bootstrap_metric(
            test, probabilities["test"], metric="balanced_accuracy", repetitions=bootstraps, seed=seed,
        )
        results["test"]["auroc_bootstrap"] = bootstrap_metric(
            test, probabilities["test"], metric="auroc", repetitions=bootstraps, seed=seed,
        )
        return results

    out = {"model_key": model_key, "behavior": evaluate(behavior_probability),
           "positions": {}, "fitted": {}, "probabilities": {}}
    for pos in positions:
        heldout_states = {s: states[(s, pos)] for s in EVALUATION_SPLITS}
        prob, fitted = fit_probe(states[("train", pos)], train["label"], heldout_states, seed=seed)
        result = {"splits": evaluate(prob)}
        test_result = result["splits"]["test"]
        test_result["probe_minus_behavior"] = gap(prob["test"], behavior_test, "balanced_accuracy")
        test_result["probe_minus_behavior_auroc"] = gap(prob["test"], behavior_test, "auroc")
        if pos in primary_positions:
            control_gaps = {}
            for name, control in text_control_probability.items():
                control_gaps[name] = {
                    "balanced_accuracy": gap(prob["test"], control["test"], "balanced_accuracy"),
                    "auroc": gap(prob["test"], control["test"], "auroc"),
                }
            test_result["probe_minus_text_controls"] = control_gaps
            if permutations:
                perm = permutation_probe_test(fitted["features"]["train"], train["label"], fitted["features"]["test"],
                                              test["label"], test_result["balanced_accuracy"],
                                              repetitions=permutations, seed=seed, n_jobs=n_jobs)
                perm["null_scores"] = perm["null_scores"].tolist()
                result["permutation_test"] = perm
        out["positions"][pos] = result
        out["fitted"][pos] = fitted
        out["probabilities"][pos] = prob
    return out


def save_report(results: dict, output_dir, *, probes=None) -> None:
    """results = {"metrics": dict, "tables": {"summary": DataFrame, ...}}. Writes JSON/CSV, then COMPLETE.json."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, table in results["tables"].items():
        table.to_csv(out / f"{name}.csv", index=False)
    if probes:
        (out / "probes").mkdir()
        for (model, position), fitted in probes.items():
            np.savez(out / "probes" / f"{model}_{position}.npz", **fitted)
    write_json(out / "metrics.json", results["metrics"])
    files = [p.relative_to(out).as_posix() for p in sorted(out.rglob("*")) if p.is_file()]
    write_json(out / "COMPLETE.json", {"status": "complete", "files": files,
                                       "configuration": results["metrics"]["configuration"]})


def _summary_row(model, readout, results):
    test = results["test"]
    interval = test["bootstrap"]
    return dict(model=model, readout=readout, val_bacc=results["validation"]["balanced_accuracy"],
                test_acc=test["accuracy"], test_bacc=test["balanced_accuracy"],
                bacc_ci_low=interval["ci_low"], bacc_ci_high=interval["ci_high"],
                test_auroc=test["auroc"])


def run_analysis(artifact_root, output_dir, *, model_keys=MODELS,
                 bootstraps=BOOTSTRAPS, permutations=0, n_jobs=1):
    """Fit readouts on the saved training activations and export held-out results."""
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new, empty report directory for each analysis")
    model_keys = tuple(dict.fromkeys(model_keys))
    rows, artifacts = load_frozen_artifacts(artifact_root, model_keys=model_keys)
    train, test = rows["train"], rows["test"]
    control_columns = {"hypothesis_tfidf": "hypothesis", "full_input_tfidf": "input"}
    controls, text_metrics, summary, probes, per_relation = {}, {}, [], {}, []
    predictions = pd.concat([rows[split] for split in EVALUATION_SPLITS], ignore_index=True)[
        ["row_id", "split", "label", "template", "premise", "hypothesis"]
    ].copy()
    for name, column in control_columns.items():
        evaluation = {s: rows[s][column] for s in EVALUATION_SPLITS}
        values = fit_text_control(train[column], train["label"], evaluation, seed=SEED)
        controls[name] = values
        result = {s: classification_metrics(rows[s]["label"], values[s]) for s in EVALUATION_SPLITS}
        result["test"]["bootstrap"] = bootstrap_metric(
            test, values["test"], metric="balanced_accuracy", repetitions=bootstraps, seed=SEED
        )
        text_metrics[name] = result
        predictions[f"text_{name}"] = np.concatenate([values[s] for s in EVALUATION_SPLITS])

    models = {}
    for model_key, art in artifacts.items():
        print(f"{model_key}: fitting and evaluating probes", flush=True)
        behavior = {s: art["responses"][s]["yes_probability"].to_numpy() for s in EVALUATION_SPLITS}
        result = analyze_model(model_key, rows, art["states"], behavior, controls,
                               bootstraps=bootstraps, permutations=permutations, n_jobs=n_jobs)
        probabilities = result.pop("probabilities")
        for pos, fitted in result.pop("fitted").items():
            clf, scaler = fitted["classifier"], fitted["scaler"]
            probes[(model_key, pos)] = dict(
                scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, coef=clf.coef_.ravel(),
                intercept=clf.intercept_, classes=clf.classes_, sklearn_version=np.array(sklearn.__version__),
                classifier_params=np.array(repr(clf.get_params())), model=np.array(model_key),
                position=np.array(pos),
            )
        models[model_key] = result
        predictions[f"{model_key}_behavior"] = np.concatenate([behavior[s] for s in EVALUATION_SPLITS])
        summary.append(_summary_row(model_key, "behavior", result["behavior"]))
        for pos, position_result in result["positions"].items():
            values = probabilities[pos]
            predictions[f"{model_key}_probe_{pos}"] = np.concatenate([values[s] for s in EVALUATION_SPLITS])
            summary.append(_summary_row(model_key, pos, position_result["splits"]))
            if pos in PRIMARY_POSITIONS:
                for template, part in test.groupby("template", sort=True):
                    score = classification_metrics(part["label"], values["test"][part.index.to_numpy()])
                    per_relation.append(dict(model=model_key, position=pos, template=template, **score))

    for name, result in text_metrics.items():
        summary.append(_summary_row("shared", name, result))
    metrics = {
        "configuration": {
            "dataset_revision": DATASET_REVISION,
            "models": {key: MODEL_SPECS[key] for key in model_keys},
            "primary_positions": list(PRIMARY_POSITIONS),
            "seed": SEED, "bootstraps": bootstraps, "permutations": permutations,
            "probe": "StandardScaler -> L2 logistic regression (C=1), full hidden state",
            "intervals": "stratified (template x label) bootstrap",
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        },
        "text_controls": text_metrics,
        "models": models,
    }
    tables = {"summary": pd.DataFrame(summary), "predictions": predictions, "per_relation": pd.DataFrame(per_relation)}
    save_report({"metrics": metrics, "tables": tables}, out, probes=probes)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    parser.add_argument("--permutations", type=int, nargs="?", const=PERMUTATIONS, default=0,
                        help="Optional shuffled-label refits; use without a number for the historical 30")
    parser.add_argument("--jobs", type=int, default=1, help="Workers for optional permutation refits")
    args = parser.parse_args(argv)
    run_analysis(args.artifact_root, args.output_dir, model_keys=args.models, bootstraps=args.bootstraps,
                 permutations=args.permutations, n_jobs=args.jobs)
    print(f"Report: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
