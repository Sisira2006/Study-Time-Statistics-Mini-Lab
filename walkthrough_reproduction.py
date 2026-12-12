"""Reproduction of the basic Sheet 3-style walkthrough using the supplied sample values."""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("WALKTHROUGH REPRODUCTION")
print("Study hours:", study_hours.tolist())
print("Quiz marks:", quiz_marks.tolist())
print("Mean study hours:", round(float(np.mean(study_hours)), 4))
print("Median study hours:", round(float(np.median(study_hours)), 4))
print("Dot product of first three paired values:",
      float(np.dot(study_hours[:3], quiz_marks[:3])))
print("Correlation:", round(float(np.corrcoef(study_hours, quiz_marks)[0, 1]), 4))
