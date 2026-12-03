
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

# Paths
root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Check the selected motion and gaze files.")
parser.add_argument("--processed-dir", type=Path, default=root / "Data" / "Processed Data")
parser.add_argument("--strict", action="store_true", help="Exit with an error if any check fails.")
args = parser.parse_args()
processed = args.processed_dir
participants = [46, 47, 48, 49, 50, 51, 52, 53, 55, 56] # participant ID numbers


# Go through each participant and their recording sessions
files_checked = 0
files_with_issues = 0
for participant in participants:
    person_folder = processed / str(participant)

    for session in sorted(person_folder.iterdir()):
        if not session.is_dir():
            continue

        print(f"\nParticipant {participant} - {session.name}")

        # Check both motion and eye tracking files
        for filename in ["vr-controllers.csv", "eye-tracking.csv"]:
            file_path = session / filename

            rows = 0
            missing = 0
            invalid = 0
            duplicates = 0
            backwards = 0
            gaps = 0
            invalid_wall_clock = 0
            unordered_wall_clock = 0
            wall_clock_gaps = 0

            previous_time = None
            previous_timestamp = None

            # Read the CSV file
            with file_path.open(newline="", encoding="utf-8-sig") as infile:
                reader = csv.DictReader(infile)

                for row in reader:
                    rows += 1

                    # Feature extraction uses the absolute timestamp, so check it too.
                    try:
                        timestamp = datetime.fromisoformat(row["timestamp"])
                    except (ValueError, TypeError):
                        invalid_wall_clock += 1
                    else:
                        if previous_timestamp is not None:
                            timestamp_gap = (timestamp - previous_timestamp).total_seconds()
                            if timestamp_gap <= 0:
                                unordered_wall_clock += 1
                            elif timestamp_gap > 1:
                                wall_clock_gaps += 1
                        previous_timestamp = timestamp

                    # Check each sensor measurement
                    for column, value in row.items():

                        # Skip timestamps for the sensor value checks
                        if column in ["timestamp", "delta_time_ms"]:
                            continue

                        # Check for empty measurements
                        if value is None or value.strip() == "":
                            missing += 1
                            continue

                        # Check for values that are not valid numbers
                        try:
                            number = float(value)
                            if not math.isfinite(number):
                                invalid += 1
                        except ValueError:
                            invalid += 1

                    # Check elapsed timestamps
                    try:
                        current_time = float(row["delta_time_ms"])
                    except (ValueError, TypeError):
                        invalid += 1
                        continue

                    if not math.isfinite(current_time):
                        invalid += 1
                        continue

                    if previous_time is not None:
                        difference = current_time - previous_time

                        if difference == 0:
                            duplicates += 1
                        elif difference < 0:
                            backwards += 1
                        elif difference > 1000:
                            gaps += 1

                    previous_time = current_time

            # Print results for this file
            print(f"  {filename}")
            print(f"    Rows: {rows}")
            print(f"    Missing sensor values: {missing}")
            print(f"    Invalid values: {invalid}")
            print(f"    Duplicate timestamps: {duplicates}")
            print(f"    Backward timestamps: {backwards}")
            print(f"    Gaps over 1 second: {gaps}")
            print(f"    Invalid absolute timestamps: {invalid_wall_clock}")
            print(f"    Duplicate or backward absolute timestamps: {unordered_wall_clock}")
            print(f"    Absolute timestamp gaps over 1 second: {wall_clock_gaps}")

            files_checked += 1
            if rows < 2 or any((missing, invalid, duplicates, backwards, gaps,
                                invalid_wall_clock, unordered_wall_clock, wall_clock_gaps)):
                files_with_issues += 1

print(f"Checked {files_checked} files. Files with issues: {files_with_issues}.")
if args.strict and (files_with_issues or files_checked != 40):
    raise SystemExit("Expected 40 files to pass the data checks. See the details above.")
