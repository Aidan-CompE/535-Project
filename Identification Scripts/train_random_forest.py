"""Train random forests on session 1 and evaluate sensor groups on session 2."""

import argparse
import csv
import json
import math
from pathlib import Path

from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parent.parent
TRAIN_SESSION, TEST_SESSION = 1, 2
N_TREES, RANDOM_SEED = 200, 42
MOVEMENT_STATS = ("avg_speed", "speed_std", "avg_rotation", "rotation_std")
SENSOR_COLUMNS = {
    "head": [f"hmd_{stat}" for stat in MOVEMENT_STATS],
    "controllers": [
        f"{device}_{stat}"
        for device in ("left_controller", "right_controller")
        for stat in MOVEMENT_STATS
    ],
    "gaze": ["gaze_avg_change", "gaze_change_std"],
}
FEATURE_COLUMNS = [column for columns in SENSOR_COLUMNS.values() for column in columns]


def load_windows(path):
    """Read sensor inputs and keep participant, session, and window as metadata."""
    sessions = {TRAIN_SESSION: [], TEST_SESSION: []}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"participant", "session", "window", *FEATURE_COLUMNS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
        for row in reader:
            participant, session, window = (int(row[name]) for name in ("participant", "session", "window"))
            key = (participant, session, window)
            if session not in sessions:
                raise ValueError(f"Unexpected session {session} on CSV line {reader.line_num}.")
            if key in seen:
                raise ValueError(f"Duplicate participant/session/window: {key}")
            seen.add(key)
            features = [float(row[column]) for column in FEATURE_COLUMNS]
            if not all(math.isfinite(value) for value in features):
                raise ValueError(f"Nonfinite feature on CSV line {reader.line_num}.")
            sessions[session].append((participant, window, features))

    training, testing = sessions[TRAIN_SESSION], sessions[TEST_SESSION]
    train_people = {participant for participant, _, _ in training}
    test_people = {participant for participant, _, _ in testing}
    if len(train_people) < 2 or train_people != test_people:
        raise ValueError("Both sessions must contain the same set of at least two participants.")
    return training, testing


def fit_and_score(group, columns, training, testing, train_y, test_y):
    # Keep the same windows for every run and change only the feature columns.
    indices = [FEATURE_COLUMNS.index(column) for column in columns]
    train_x = [[features[index] for index in indices] for _, _, features in training]
    test_x = [[features[index] for index in indices] for _, _, features in testing]
    forest = RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_SEED)
    forest.fit(train_x, train_y)
    predicted = [int(guess) for guess in forest.predict(test_x)]
    return {
        "sensor_group": group,
        "feature_count": len(columns),
        "correct_test_windows": sum(actual == guess for actual, guess in zip(test_y, predicted)),
        "accuracy": float(accuracy_score(test_y, predicted)),
        "macro_f1": float(f1_score(test_y, predicted, average="macro")),
    }, predicted


def save_comparison(output_dir, scores, predictions, testing, train_count, reference_accuracy):
    metrics_path = output_dir / "random_forest_sensor_comparison.csv"
    fields = [
        "sensor_group", "feature_count", "train_windows", "test_windows",
        "correct_test_windows", "accuracy", "macro_f1", "most_frequent_accuracy",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for score in scores:
            writer.writerow({
                **score,
                "train_windows": train_count,
                "test_windows": len(testing),
                "most_frequent_accuracy": reference_accuracy,
            })

    predictions_path = output_dir / "random_forest_sensor_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["sensor_group", "session", "window", "actual_participant", "predicted_participant"])
        for score, guesses in zip(scores, predictions):
            for (participant, window, _), guess in zip(testing, guesses):
                writer.writerow([score["sensor_group"], TEST_SESSION, window, participant, guess])

    print(f"Train on {train_count} session 1 windows, test on {len(testing)} session 2 windows.")
    print(f"Most-frequent-guess accuracy: {reference_accuracy:.2%}")
    for score in scores:
        print(f"{score['sensor_group']}: {score['accuracy']:.2%} "
              f"({score['correct_test_windows']}/{len(testing)}) "
              f"| macro F1 {score['macro_f1']:.3f}")
    print(f"Saved {metrics_path} and {predictions_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "Data" / "Processed Data" / "features.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Results")
    parser.add_argument("--compare", action="store_true", help="Compare head, controllers, gaze, and combined features.")
    args = parser.parse_args()

    training, testing = load_windows(args.features)
    # Participant IDs are the labels the model learns to predict.
    train_y = [participant for participant, _, _ in training]
    test_y = [participant for participant, _, _ in testing]

    # The reference learns the most frequent label without any sensor features.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit([[0]] * len(training), train_y)
    dummy_predictions = dummy.predict([[0]] * len(testing))
    reference_accuracy = float(accuracy_score(test_y, dummy_predictions))

    groups = {**SENSOR_COLUMNS, "combined": FEATURE_COLUMNS} if args.compare else {"combined": FEATURE_COLUMNS}
    scores, predictions = [], []
    for group, columns in groups.items():
        score, predicted = fit_and_score(group, columns, training, testing, train_y, test_y)
        scores.append(score)
        predictions.append(predicted)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.compare:
        save_comparison(args.output_dir, scores, predictions, testing, len(training), reference_accuracy)
        return

    score = scores[0]
    predicted = predictions[0]
    metrics = {
        "model": "random_forest",
        "sensor_group": "combined",
        "scikit_learn_version": sklearn_version,
        "n_estimators": N_TREES,
        "random_seed": RANDOM_SEED,
        "train_session": TRAIN_SESSION,
        "test_session": TEST_SESSION,
        "train_windows": len(training),
        "test_windows": len(testing),
        "participant_count": len(set(train_y)),
        "correct_test_windows": score["correct_test_windows"],
        "accuracy": score["accuracy"],
        "macro_f1": score["macro_f1"],
        "most_frequent_guess": int(dummy_predictions[0]),
        "most_frequent_accuracy": reference_accuracy,
        "feature_columns": FEATURE_COLUMNS,
    }
    metrics_path = args.output_dir / "random_forest_combined_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    predictions_path = args.output_dir / "random_forest_combined_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["session", "window", "actual_participant", "predicted_participant"])
        for (participant, window, _), guess in zip(testing, predicted):
            writer.writerow([TEST_SESSION, window, participant, guess])

    print(f"Trained on {len(training)} session 1 windows using {len(FEATURE_COLUMNS)} sensor features.")
    print(f"Tested on {len(testing)} session 2 windows from {metrics['participant_count']} participants.")
    print(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct_test_windows']}/{len(testing)})")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    print(f"Most-frequent-guess accuracy: {metrics['most_frequent_accuracy']:.2%}")
    print(f"Saved {metrics_path} and {predictions_path}")


if __name__ == "__main__":
    main()
