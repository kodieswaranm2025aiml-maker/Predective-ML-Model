# predict_new.py
#
# Use this script to predict pass/fail for new students
# after you've already trained the models.
#
# Usage:
#   python predict_new.py
#
# You can swap in your own data by editing the `new_students` dict below.

import pandas as pd
import joblib
import os

MODEL_PATH  = "models/random_forest.pkl"
SCALER_PATH = "models/scaler.pkl"

if not os.path.exists(MODEL_PATH):
    print("Model not found. Run predictive_model.py first.")
    exit()

model  = joblib.load(MODEL_PATH)
# scaler not needed for RF, but loaded in case you switch to LR
# scaler = joblib.load(SCALER_PATH)

# plug in details for new students here
new_students = pd.DataFrame([
    {
        "study_hours"  : 7.5,
        "attendance"   : 88.0,
        "prev_score"   : 72.0,
        "assignments"  : 9,
        "sleep_hours"  : 7.0,
        "part_time_job": 0,
        "internet_hrs" : 2.5,
        "parent_edu"   : 2
    },
    {
        "study_hours"  : 2.0,
        "attendance"   : 52.0,
        "prev_score"   : 41.0,
        "assignments"  : 3,
        "sleep_hours"  : 5.0,
        "part_time_job": 1,
        "internet_hrs" : 6.0,
        "parent_edu"   : 0
    },
    {
        "study_hours"  : 5.0,
        "attendance"   : 75.0,
        "prev_score"   : 63.0,
        "assignments"  : 6,
        "sleep_hours"  : 6.5,
        "part_time_job": 0,
        "internet_hrs" : 3.0,
        "parent_edu"   : 1
    }
])

preds  = model.predict(new_students)
probs  = model.predict_proba(new_students)[:, 1]

new_students["Prediction"]  = ["Pass" if p == 1 else "Fail" for p in preds]
new_students["Confidence%"] = (probs * 100).round(1)

print("\nPrediction Results:")
print("=" * 60)
print(new_students[["study_hours","attendance","prev_score",
                     "Prediction","Confidence%"]].to_string(index=False))
print("=" * 60)
