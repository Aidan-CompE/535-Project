"""Rebuild the revised project in a temporary folder and compare its results."""

import argparse
import csv
import hashlib
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
RESULT_FILES = (
    "random_forest_sensor_comparison.csv",
    "random_forest_sensor_predictions.csv",
    "participant_accuracy.csv",
)
CHART_FILES = ("sensor_group_accuracy.png", "combined_confusion_matrix.png")


def verify_original_recordings(original):
    with (ROOT / "Data" / "Recording Checksums.csv").open(newline="", encoding="utf-8") as source:
        entries = list(csv.DictReader(source))
    paths = {entry["path"] for entry in entries}
    available = {path.relative_to(original).as_posix() for path in original.glob("*/*/*.csv")}
    if len(paths) != 40 or len(entries) != len(paths) or paths != available:
        raise ValueError("The original data must contain the 40 CSV recordings in the checksum list.")

    for entry in entries:
        # Git checkouts may represent the same CSV with LF or CRLF line endings.
        data = (original / entry["path"]).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.md5(data).hexdigest()
        if len(data) != int(entry["publisher_bytes"]) or digest != entry["publisher_md5"]:
            raise ValueError(f"Recording does not match the publisher checksum: {entry['path']}")
    print("Verified all 40 original recordings against the publisher checksums.", flush=True)


def run_script(script, *arguments):
    print(f"Running {script.name}", flush=True)
    completed = subprocess.run(
        [sys.executable, "-B", str(script), *map(str, arguments)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode:
        print(completed.stdout)
        raise RuntimeError(f"{script.name} exited with status {completed.returncode}.")
    if script.name == "check_data.py":
        print(completed.stdout.splitlines()[-1], flush=True)


def compare_text(rebuilt, saved):
    # Universal newlines allow either Windows or Unix checkouts.
    if rebuilt.read_text(encoding="utf-8") != saved.read_text(encoding="utf-8"):
        raise ValueError(f"Fresh output differs from the saved file: {saved}")


def compare_features(rebuilt, saved):
    with rebuilt.open(newline="", encoding="utf-8") as actual, saved.open(newline="", encoding="utf-8") as expected:
        actual_rows, expected_rows = csv.DictReader(actual), csv.DictReader(expected)
        if actual_rows.fieldnames != expected_rows.fieldnames:
            raise ValueError("The feature table columns differ.")
        keys = ("participant", "session", "window")
        feature_names = [name for name in actual_rows.fieldnames if name not in keys]
        max_difference = 0.0
        for row_number, (row, reference) in enumerate(zip(actual_rows, expected_rows, strict=True), start=2):
            if any(row[key] != reference[key] for key in keys):
                raise ValueError(f"Feature window identifiers differ on line {row_number}.")
            for name in feature_names:
                actual_value, expected_value = float(row[name]), float(reference[name])
                if not math.isfinite(actual_value) or not math.isclose(
                    actual_value, expected_value, rel_tol=0, abs_tol=1e-8
                ):
                    raise ValueError(f"Feature {name} differs on line {row_number}.")
                max_difference = max(max_difference, abs(actual_value - expected_value))
    print(f"Matched the feature table within 1e-8. Largest difference: {max_difference:.2g}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Project folder containing the saved data and results.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    original = repo / "Data" / "Original Data"
    saved_processed = repo / "Data" / "Processed Data"
    saved_results = repo / "Results"
    preprocessing = ROOT / "Preprocessing Scripts"
    identification = repo / "Identification Scripts"

    verify_original_recordings(original)
    with TemporaryDirectory(prefix="535-verification-") as temporary:
        scratch = Path(temporary)
        processed = scratch / "Processed Data"
        results = scratch / "Results"
        run_script(preprocessing / "select_columns.py", "--original-dir", original, "--processed-dir", processed)
        run_script(preprocessing / "check_data.py", "--processed-dir", processed, "--strict")
        run_script(preprocessing / "extract_features.py", "--processed-dir", processed)

        generated = sorted(processed.glob("*/*/*.csv"))
        expected = sorted(saved_processed.glob("*/*/*.csv"))
        if [path.relative_to(processed) for path in generated] != [path.relative_to(saved_processed) for path in expected]:
            raise ValueError("The rebuilt and saved processed folders contain different session CSVs.")
        for path in generated:
            compare_text(path, saved_processed / path.relative_to(processed))
        features = processed / "features.csv"
        print(f"Matched {len(generated)} processed recordings.", flush=True)
        compare_features(features, saved_processed / "features.csv")

        trainer = identification / "train_random_forest.py"
        run_script(trainer, "--features", features, "--output-dir", results, "--compare")
        run_script(identification / "evaluate_results.py", "--results-dir", results)
        for name in RESULT_FILES:
            compare_text(results / name, saved_results / name)
        print("Matched the saved model scores, predictions, and participant accuracy table.", flush=True)

        for name in CHART_FILES:
            rebuilt = (results / name).read_bytes()
            saved = (saved_results / name).read_bytes()
            if rebuilt == saved:
                print(f"Matched {name} byte for byte.", flush=True)
            elif rebuilt.startswith(b"\x89PNG\r\n\x1a\n") and saved.startswith(b"\x89PNG\r\n\x1a\n"):
                print(f"Regenerated {name} from the matching tables. Compare the PNGs visually because the rendering differs.", flush=True)
            else:
                raise ValueError(f"Invalid chart file: {name}")
    print("End-to-end verification complete.")


if __name__ == "__main__":
    main()
