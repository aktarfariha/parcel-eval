"""Small demo with made-up data: is the model better than always guessing 'crop'?"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from parcel_eval import evaluate_leave_area_out

rng = np.random.default_rng(42)
n = 300
X = rng.normal(size=(n, 5))  # stand-in for parcel features (colour, texture, shape...)
y = np.where(X[:, 0] + 0.5 * X[:, 1] > -0.5, "crop", "other")  # mostly crop fields
areas = np.repeat(["north", "centre", "south"], n // 3)

for r in evaluate_leave_area_out(lambda: RandomForestClassifier(random_state=0), X, y, areas):
    print(
        f"held out {r['held_out_area']:>6}: accuracy {r['accuracy']:.2f} | "
        f"always '{r['baseline_label']}' {r['baseline_accuracy']:.2f} | gain {r['gain']:+.2f}"
    )
