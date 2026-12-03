# 535-Project

This project compares head motion, controller motion, and eye gaze for user
identification across two recording sessions. The revised experiment uses
ten participants from the Who Is Alyx? dataset.

- [Project guide](Project%20Guide.txt) explains the methods, software, results,
  and references.
- [Evaluation notes](Results/Evaluation.txt) summarize the sensor comparison,
  model errors, and privacy implications.
- [Sensor accuracy chart](Results/sensor_group_accuracy.png) and
  [confusion matrix](Results/combined_confusion_matrix.png) show the main results.

From the repository root, with the Python dependencies installed, run
`python verify_project.py` to rerun and check the analysis in a temporary folder.
