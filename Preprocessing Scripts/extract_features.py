import argparse
import csv
import math
import statistics
from datetime import datetime
from pathlib import Path

# Default paths use the project folder regardless of the working directory.
root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Extract movement and gaze features from ten-second windows.")
parser.add_argument("--processed-dir", type=Path, default=root / "Data" / "Processed Data")
processed = parser.parse_args().processed_dir
participants = [46, 47, 48, 49, 50, 51, 52, 53, 55, 56]

window_size = 10  # seconds


### FUNCTIONS FOR CALCULATING FEATURES ###

# Calculate the average and variation of a list of values
def get_stats(values):
    if len(values) == 0:
        return 0, 0
    if len(values) == 1:
        return values[0], 0
    return statistics.mean(values), statistics.stdev(values)


# Calculate movement speed using XYZ positions
def get_speeds(rows, device):
    speeds = []

    for i in range(1, len(rows)):
        previous = rows[i - 1]
        current = rows[i]

        dt = (current["time"] - previous["time"]).total_seconds()

        if dt <= 0:
            continue

        dx = float(current[f"{device}_pos_x"]) - float(previous[f"{device}_pos_x"])
        dy = float(current[f"{device}_pos_y"]) - float(previous[f"{device}_pos_y"])
        dz = float(current[f"{device}_pos_z"]) - float(previous[f"{device}_pos_z"])

        distance = math.sqrt(dx**2 + dy**2 + dz**2)
        speeds.append(distance / dt)

    return speeds


# Calculate how quickly a device rotates
def get_rotations(rows, device):
    rotations = []

    for i in range(1, len(rows)):
        previous = rows[i - 1]
        current = rows[i]

        dt = (current["time"] - previous["time"]).total_seconds()

        if dt <= 0:
            continue

        axes = ["w", "x", "y", "z"]

        q1 = [float(previous[f"{device}_rot_{axis}"]) for axis in axes]
        q2 = [float(current[f"{device}_rot_{axis}"]) for axis in axes]

        # Quaternion difference gives the change in orientation
        dot = sum(a * b for a, b in zip(q1, q2))
        length1 = math.sqrt(sum(a**2 for a in q1))
        length2 = math.sqrt(sum(b**2 for b in q2))

        if length1 == 0 or length2 == 0:
            continue

        dot = abs(dot / (length1 * length2))
        dot = min(1, dot)

        angle = 2 * math.acos(dot)
        rotations.append(angle / dt)

    return rotations


# Calculate changes in eye gaze direction
def get_gaze_changes(rows):
    changes = []

    for i in range(1, len(rows)):
        previous = rows[i - 1]
        current = rows[i]

        dt = (current["time"] - previous["time"]).total_seconds()

        if dt <= 0:
            continue

        axes = ["x", "y", "z"]
        g1 = [float(previous[f"gaze_direction_combined_local_{axis}"]) for axis in axes]
        g2 = [float(current[f"gaze_direction_combined_local_{axis}"]) for axis in axes]

        dot = sum(a * b for a, b in zip(g1, g2))
        length1 = math.sqrt(sum(a**2 for a in g1))
        length2 = math.sqrt(sum(b**2 for b in g2))

        if length1 == 0 or length2 == 0:
            continue

        dot = dot / (length1 * length2)
        dot = max(-1, min(1, dot))

        angle = math.acos(dot)
        changes.append(angle / dt)

    return changes


### READ THE SELECTED DATA ###

all_features = []

for participant in participants:
    person_folder = processed / str(participant)

    sessions = sorted(folder for folder in person_folder.iterdir() if folder.is_dir())

    for session_number, session in enumerate(sessions, start=1):

        # Load the motion and eye tracking recordings
        motion_rows = []
        eye_rows = []

        for filename, data in [
            ("vr-controllers.csv", motion_rows),
            ("eye-tracking.csv", eye_rows),
        ]:
            with (session / filename).open(newline="") as infile:
                reader = csv.DictReader(infile)

                for row in reader:
                    row["time"] = datetime.fromisoformat(row["timestamp"])
                    data.append(row)

        motion_rows.sort(key=lambda row: row["time"])
        eye_rows.sort(key=lambda row: row["time"])

        # Find the time period shared by both recordings
        start_time = max(motion_rows[0]["time"], eye_rows[0]["time"])
        end_time = min(motion_rows[-1]["time"], eye_rows[-1]["time"])

        duration = (end_time - start_time).total_seconds()
        total_windows = int(duration // window_size)

        # Put each measurement into its corresponding 10 second window
        motion_windows = [[] for _ in range(total_windows)]
        eye_windows = [[] for _ in range(total_windows)]

        for row in motion_rows:
            seconds = (row["time"] - start_time).total_seconds()
            index = int(seconds // window_size)
            if 0 <= index < total_windows:
                motion_windows[index].append(row)

        for row in eye_rows:
            seconds = (row["time"] - start_time).total_seconds()
            index = int(seconds // window_size)
            if 0 <= index < total_windows:
                eye_windows[index].append(row)


        ### EXTRACT FEATURES FROM EACH WINDOW ###

        for i in range(total_windows):
            motion = motion_windows[i]
            eye = eye_windows[i]

            # Skip windows without enough measurements
            if len(motion) < 2 or len(eye) < 2:
                continue

            features = {
                "participant": participant,
                "session": session_number,
                "window": i,
            }

            # Headset and controller movement features
            for device in ["hmd", "left_controller", "right_controller"]:
                speeds = get_speeds(motion, device)
                rotations = get_rotations(motion, device)

                avg_speed, speed_std = get_stats(speeds)
                avg_rotation, rotation_std = get_stats(rotations)

                features[f"{device}_avg_speed"] = avg_speed
                features[f"{device}_speed_std"] = speed_std
                features[f"{device}_avg_rotation"] = avg_rotation
                features[f"{device}_rotation_std"] = rotation_std

            # Eye gaze features
            gaze_changes = get_gaze_changes(eye)
            avg_gaze, gaze_std = get_stats(gaze_changes)

            features["gaze_avg_change"] = avg_gaze
            features["gaze_change_std"] = gaze_std

            all_features.append(features)

        print(f"Processed participant {participant}, session {session_number}")


### SAVE FEATURE DATA ###

# Save all features in a single CSV for machine learning
output = processed / "features.csv"

with output.open("w", newline="") as outfile:
    writer = csv.DictWriter(outfile, fieldnames=all_features[0].keys())
    writer.writeheader()
    writer.writerows(all_features)

print(f"\nCreated: {output}")
print(f"Total feature rows: {len(all_features)}")
