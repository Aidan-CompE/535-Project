select_columns.py
This script takes the 10 raw participants data and selects the columns we want to train and experiment on. This includes the headset and controller position and rotation data and the eye gaze data. It takes five minute sessions from each person and creates new processed data and puts the processed CSV files in our correct folder for processed data.

ALSO BE CAREFUL RUNNING ˆˆˆ this script will overwrite the CSV files if ran again and also if we delete a participant from the code, it's not going to automatically delete their data

check_data.py
This script checks that there are no missing values, values are numeric, elapsed timestamps are increasing, there are not any duplicate timestamps, and there are no gaps longer than a second. The data surprisingly passed all these checks making our job much easier.


extract_features.py
Does these things
Headset: Average speed, speed variation, average rotation rate, rotation rate variation
Left and controllers: Same as above
Eyes: Average gaze change rate and gaze change rate variation

Verification
Run python verify_project.py from the repository root to rebuild the outputs
in a temporary folder. Each preprocessing script accepts --processed-dir.
select_columns.py also accepts --original-dir. Use check_data.py --strict
to stop on missing or invalid values, timestamp problems, or an unexpected
file count. The checks cover both elapsed and absolute timestamps.
