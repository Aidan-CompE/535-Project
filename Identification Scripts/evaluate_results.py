"""Summarize the saved sensor comparison and session 2 predictions."""

import argparse
import csv
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ece535-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix, f1_score


RESULTS = Path(__file__).resolve().parent.parent / "Results"
SENSOR_NAMES = {
    "head": "Head motion",
    "controllers": "Controllers",
    "gaze": "Eye gaze",
    "combined": "Combined",
}


def read_evaluation(results):
    with (results / "random_forest_sensor_comparison.csv").open(newline="", encoding="utf-8") as source:
        score_rows = list(csv.DictReader(source))
    scores = {row["sensor_group"]: row for row in score_rows}
    if set(scores) != set(SENSOR_NAMES) or len(score_rows) != len(SENSOR_NAMES):
        raise ValueError("Expected one metrics row per sensor group.")

    groups = {group: {} for group in SENSOR_NAMES}
    with (results / "random_forest_sensor_predictions.csv").open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        for row in reader:
            group = row["sensor_group"]
            key = (int(row["actual_participant"]), int(row["session"]), int(row["window"]))
            if group not in groups or key in groups[group]:
                raise ValueError(f"Unexpected sensor group or duplicate prediction on CSV line {reader.line_num}.")
            groups[group][key] = int(row["predicted_participant"])

    test_windows = sorted(groups["combined"])
    if not test_windows or {session for _, session, _ in test_windows} != {2}:
        raise ValueError("Expected session 2 test predictions.")
    actual = [participant for participant, _, _ in test_windows]
    labels = sorted(set(actual))
    reference = float(scores["combined"]["most_frequent_accuracy"])
    matrices = {}
    for group in SENSOR_NAMES:
        if groups[group].keys() != groups["combined"].keys():
            raise ValueError(f"{group} used a different set of test windows.")
        predicted = [groups[group][key] for key in test_windows]
        if not set(predicted).issubset(labels):
            raise ValueError(f"{group} contains a prediction outside the participant labels.")

        matrix = confusion_matrix(actual, predicted, labels=labels)
        correct = int(matrix.trace())
        score = scores[group]
        if (
            int(score["test_windows"]) != len(test_windows)
            or int(score["correct_test_windows"]) != correct
            or not math.isclose(float(score["accuracy"]), correct / len(test_windows))
            or not math.isclose(float(score["macro_f1"]), f1_score(actual, predicted, average="macro"))
            or float(score["most_frequent_accuracy"]) != reference
        ):
            raise ValueError(f"{group} metrics do not agree with the saved evaluation.")
        matrices[group] = matrix
    return scores, labels, matrices


def save_sensor_chart(scores, output):
    names = list(SENSOR_NAMES.values())
    accuracy = [float(scores[group]["accuracy"]) for group in SENSOR_NAMES]
    reference = float(scores["combined"]["most_frequent_accuracy"])
    colors = ["#527994", "#527994", "#527994", "#136556"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh(names, accuracy, color=colors)
    ax.bar_label(bars, labels=[f"{value:.2%}" for value in accuracy], padding=5)
    ax.axvline(reference, color="#a35a24", linestyle="--", label=f"Constant guess ({reference:.0%})")
    ax.invert_yaxis()
    ax.set_xlim(0, max(accuracy + [reference]) * 1.35)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_title("Identification accuracy by sensor group", loc="left", fontweight="bold")
    ax.set_xlabel("Accuracy on session 2")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="x", color="#e4e9ed")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "sensor_group_accuracy.png", dpi=180)
    plt.close(fig)


def save_confusion_chart(labels, matrix, output):
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    maximum = int(matrix.max())
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
    for row, counts in enumerate(matrix):
        for col, count in enumerate(counts):
            if row == col:
                ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor="#b97927", linewidth=1.5))
            color = "white" if count >= maximum * 0.61 else "#173246"
            ax.text(col, row, str(count), ha="center", va="center", color=color,
                    fontweight="bold" if row == col else "normal")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted participant")
    ax.set_ylabel("Actual participant")
    ax.set_title("Combined model predictions on session 2\nOutlined cells are correct predictions",
                 loc="left")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Number of windows")
    fig.savefig(output / "combined_confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_participant_accuracy(labels, matrices, output):
    with (output / "participant_accuracy.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["sensor_group", "participant", "test_windows", "correct_windows", "accuracy"])
        for group, matrix in matrices.items():
            for index, participant in enumerate(labels):
                total = int(matrix[index].sum())
                correct = int(matrix[index, index])
                writer.writerow([group, participant, total, correct, correct / total])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the directory containing the results.")
    args = parser.parse_args()
    output = args.output_dir or args.results_dir

    scores, labels, matrices = read_evaluation(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_sensor_chart(scores, output)
    save_confusion_chart(labels, matrices["combined"], output)
    save_participant_accuracy(labels, matrices, output)
    print(f"Verified the saved accuracy and macro F1 for all four models. Wrote charts and participant accuracy to {output}")


if __name__ == "__main__":
    main()
