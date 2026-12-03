import argparse
import csv
from pathlib import Path
from datetime import datetime

# Default paths use the project folder regardless of the working directory.
root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Select the first five minutes shared by motion and gaze.")
parser.add_argument("--original-dir", type=Path, default=root / "Data" / "Original Data")
parser.add_argument("--processed-dir", type=Path, default=root / "Data" / "Processed Data")
args = parser.parse_args()
original, processed = args.original_dir, args.processed_dir
if original.resolve() == processed.resolve():
    parser.error("Choose a different folder for the processed data.")
participants = [46, 47, 48, 49, 50, 51, 52, 53, 55, 56] # participant ID numbers


### COLUMNS THAT WE WANT TO KEEP ###

# Headset and controller position and rotation
motion_columns = ["timestamp", "delta_time_ms"]
for device in ["hmd", "left_controller", "right_controller"]:
    for axis in "xyz":
        motion_columns.append(f"{device}_pos_{axis}")
    for axis in "wxyz":
        motion_columns.append(f"{device}_rot_{axis}")

# Eye gaze direction
eye_columns = ["timestamp", "delta_time_ms"]
for axis in "xyz":
    eye_columns.append(f"gaze_direction_combined_local_{axis}")


### ITERATE THROUGH AND SELECT DATA ###

for participant in participants:
    person_folder = original / str(participant)

    for session in sorted(person_folder.iterdir()):
        if not session.is_dir():
            continue

        motion_file = session / "vr-controllers.csv"
        eye_file = session / "eye-tracking.csv"

        # Find the start and end times of both recordings
        times = []

        for file in [motion_file, eye_file]:
            with file.open(newline="", encoding="utf-8-sig") as infile:
                reader = csv.DictReader(infile)

                first_time = None
                last_time = None

                for row in reader:
                    time = datetime.fromisoformat(row["timestamp"])

                    if first_time is None:
                        first_time = time

                    last_time = time

                times.append((first_time, last_time))

        # Find when both sensors were recording
        start_time = max(times[0][0], times[1][0])
        end_time = min(times[0][1], times[1][1])

        overlap = (end_time - start_time).total_seconds()

        if overlap <= 0:
            print(f"No overlap: Participant {participant}, {session.name}")
            continue

        # Use up to five minutes of overlapping data
        duration = min(300, overlap)

        print(f"\nParticipant {participant} - {session.name}")
        print(f"Shared recording time: {overlap:.1f} seconds")
        print(f"Selecting: {duration:.1f} seconds")

        # Process both CSV files
        for filename, columns in [
            ("vr-controllers.csv", motion_columns),
            ("eye-tracking.csv", eye_columns),
        ]:
            source = session / filename
            destination = processed / str(participant) / session.name / filename

            destination.parent.mkdir(parents=True, exist_ok=True)

            with source.open(newline="", encoding="utf-8-sig") as infile:
                reader = csv.DictReader(infile)

                # Check that the necessary columns exist
                missing = [column for column in columns if column not in reader.fieldnames]
                if missing:
                    raise ValueError(f"Missing columns in {source}: {missing}")

                # Overwrite the processed file with the selected data
                with destination.open("w", newline="") as outfile:
                    writer = csv.DictWriter(outfile, fieldnames=columns)
                    writer.writeheader()

                    for row in reader:
                        time = datetime.fromisoformat(row["timestamp"])
                        seconds = (time - start_time).total_seconds()

                        # Keep measurements within the shared time period
                        if 0 <= seconds < duration:
                            writer.writerow({column: row[column] for column in columns})

            print(f"Created: {destination}")
