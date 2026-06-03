# generate_dataset.py
# This script creates a synthetic student performance dataset
# that we'll use for predicting whether a student passes or fails.
# I kept it simple and realistic -- based on common academic features.

import pandas as pd
import numpy as np
import os

np.random.seed(7)
n = 500

study_hours   = np.random.uniform(1, 10, n).round(1)
attendance    = np.random.uniform(40, 100, n).round(1)
prev_score    = np.random.uniform(30, 95, n).round(1)
assignments   = np.random.randint(0, 11, n)
sleep_hours   = np.random.uniform(4, 9, n).round(1)
part_time_job = np.random.choice([0, 1], n, p=[0.65, 0.35])
internet_hrs  = np.random.uniform(1, 8, n).round(1)
parent_edu    = np.random.choice([0, 1, 2, 3], n)   # 0=none,1=HS,2=UG,3=PG

# Label: pass(1) or fail(0)
# weighted by study, attendance and previous score -- feels natural
score = (
    study_hours   * 4.5 +
    attendance    * 0.3 +
    prev_score    * 0.5 +
    assignments   * 1.2 +
    sleep_hours   * 1.0 -
    part_time_job * 3.0 -
    internet_hrs  * 0.8 +
    parent_edu    * 1.5 +
    np.random.normal(0, 5, n)
)
passed = (score > score.mean()).astype(int)

df = pd.DataFrame({
    "study_hours"  : study_hours,
    "attendance"   : attendance,
    "prev_score"   : prev_score,
    "assignments"  : assignments,
    "sleep_hours"  : sleep_hours,
    "part_time_job": part_time_job,
    "internet_hrs" : internet_hrs,
    "parent_edu"   : parent_edu,
    "passed"       : passed
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_data.csv", index=False)
print(f"Dataset saved  →  data/student_data.csv  ({len(df)} rows)")
print(f"Pass rate: {passed.mean()*100:.1f}%")
