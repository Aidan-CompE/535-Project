train_random_forest.py
This script reads Data/Processed Data/features.csv after the preprocessing scripts
have run. Each row summarizes one 10-second window. The combined model uses
14 sensor features from the headset, both controllers, and eye gaze.

- Train on session 1 and test on session 2 for the same ten participants.
- Use the participant ID as the label. Session and window numbers organize the
  split and results. The model receives only sensor features as inputs.
- Use 200 trees with random seed 42 so the first experiment can be repeated.
- Compare with a simple reference that always guesses the most frequent
  participant in the training session. Here the ten participants have equal
  counts, so that reference scores 10% on the test session.
- Report accuracy and macro F1. Macro F1 gives each participant equal weight.
- Save the metrics and individual predictions in Results/.

Run from the repository root using Python with scikit-learn installed.
The saved comparison used scikit-learn 1.9.1.

Sensor comparison
Run the script with --compare to train four separate models.

python "Identification Scripts/train_random_forest.py" --compare

- Head uses four features for headset speed and rotation.
- Controllers use eight features for left and right controller speed and rotation.
- Gaze uses two features for average gaze change rate and its variation.
- Combined uses all 14 features.
- All four models train on the same 290 session 1 windows and test on the same
  290 session 2 windows. They use the same tree count and random seed.
- Controllers scored highest of the individual groups at 15.17%. Head scored
  11.38%, gaze scored 12.41%, and combined scored 18.28% on this split.
- Results/random_forest_sensor_comparison.csv has the summary for the four runs,
  including the combined model's 53 correct predictions out of 290 test windows.
- Results/random_forest_sensor_predictions.csv has a prediction for each test
  window and sensor group. Repeating the command replaces both CSVs.

evaluate_results.py
Run this script after the sensor comparison to check the saved scores against
the predictions and produce the evaluation charts and participant scores.
The charts were generated with Matplotlib 3.11.2.

python "Identification Scripts/evaluate_results.py"

- Results/sensor_group_accuracy.png compares the four models with the 10%
  guessing reference.
- Results/combined_confusion_matrix.png shows which participants the combined
  model identified correctly and which ones it confused.
- Results/participant_accuracy.csv lists the correct and total windows for
  each participant in each sensor group.
- Results/Evaluation.txt records the findings and the privacy interpretation.
