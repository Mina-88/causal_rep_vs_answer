
import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

MODEL_STYLE = {
    "llama": ("Llama", "#2166AC", "o", -0.11),
    "qwen": ("Qwen", "#D95F0E", "s", 0.11),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def plot_summary(summary, output):
    """Draw balanced accuracy and its bootstrap interval for each readout."""
    rows = {(row["model"], row["readout"]): row for row in summary}
    labels = {
        "post_hypothesis": "Hypothesis-end probe",
        "decision": "Last-prompt-token probe",
        "pre_hypothesis": "Premise-end probe",
        "full_input_tfidf": "Hypothesis-end TF-IDF",
        "behavior": "Model behavior",
    }
    fig, ax = plt.subplots(figsize=(5.6, 2.9), constrained_layout=True)

    def draw(row, y, color, marker, legend=None):
        estimate = float(row["test_bacc"])
        low, high = float(row["bacc_ci_low"]), float(row["bacc_ci_high"])
        ax.hlines(y, low, high, color=color)
        ax.plot([low, high], [y, y], "|", color=color, markersize=5)
        ax.plot(estimate, y, marker, color=color, markersize=5, label=legend)

    for y, readout in enumerate(labels):
        if readout == "full_input_tfidf":
            draw(rows["shared", readout], y, "#555555", "D", "Shared text control")
            continue
        for key, style in MODEL_STYLE.items():
            name, color, marker, offset = style
            draw(rows[key, readout], y + offset, color, marker, name if y == 0 else None)

    ax.set_yticks(range(len(labels)), list(labels.values()))
    ax.invert_yaxis()
    ax.axvline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set(xlabel="Test balanced accuracy", title="Gold-answer decoding and controls")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    save_figure(fig, output, "main_results")


def plot_relations(results, output):
    """Draw the hypothesis-end probe score for each causal relation."""
    scores = {(row["model"], row["template"]): row for row in results}
    relations = [row["template"] for row in results if row["model"] == "llama"]
    values, labels = [], []
    for relation in relations:
        row_values = []
        for model in MODEL_STYLE:
            row_values.append(float(scores[model, relation]["balanced_accuracy"]))
        values.append(row_values)
        positives = scores["llama", relation]["n_positive"]
        name = relation.removeprefix("has_").capitalize()
        labels.append(f"{name} ($n_+={positives}$)")

    fig, ax = plt.subplots(figsize=(5.6, 2.25), constrained_layout=True)
    heatmap = ax.imshow(values, cmap="YlGnBu", vmin=0.5, vmax=1, aspect="auto")
    ax.set_xticks(range(len(MODEL_STYLE)), [style[0] for style in MODEL_STYLE.values()])
    ax.set_yticks(range(len(relations)), labels)
    ax.set_title("Hypothesis-end decoding by causal relation")
    for row_index, row_values in enumerate(values):
        for column_index, score in enumerate(row_values):
            ax.text(column_index, row_index, f"{score:.3f}", ha="center", va="center",
                    color="white" if score >= 0.8 else "#111111")
    fig.colorbar(heatmap, ax=ax, label="Balanced accuracy")
    save_figure(fig, output, "relation_heatmap")


def make_figures(report_dir, output_dir):
    report, output = Path(report_dir), Path(output_dir)
    summary = read_csv(report / "summary.csv")
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.size": 9.5, "pdf.fonttype": 42}):
        plot_summary(summary, output)
        plot_relations(read_csv(report / "per_relation.csv"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    make_figures(args.report_dir, args.output_dir)
