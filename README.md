# parcel-eval

![CI](https://github.com/YOUR-USERNAME/parcel-eval/actions/workflows/ci.yml/badge.svg)

Honest evaluation tools for land-parcel classification, taken from my GeoAI parcel
delineation project (Segment Anything Model + Random Forest + active learning).

## Why

While testing my parcel classifier, the model was right **86%** of the time on new
parcels. That sounds strong, but **70%** of the parcels were crop fields, so always
guessing "crop field" was already right 70% of the time. The real gain was much
smaller than the headline number.

Nearby parcels also look alike, so a random train/test split lets a model
"remember" its neighbours. Holding out whole areas is a fairer test.

This package makes both checks routine:

- `gain_over_baseline` reports accuracy **next to** the always-guess-the-most-common-label baseline.
- `evaluate_leave_area_out` trains on all areas but one and tests on the held-out area, for every area.

## Install

```bash
pip install -e ".[dev]"
```

## Use

```python
from sklearn.ensemble import RandomForestClassifier
from parcel_eval import evaluate_leave_area_out

results = evaluate_leave_area_out(lambda: RandomForestClassifier(random_state=0), X, y, areas)
for r in results:
    print(r["held_out_area"], r["accuracy"], r["baseline_accuracy"], r["gain"])
```

Run the demo with made-up data: `python examples/demo.py`

## Tests

```bash
ruff check .
pytest -q
```

Tests run automatically on every push through GitHub Actions.

## How this was built

I wrote this with an AI coding agent (Claude). I defined what to check and why,
reviewed the code and tests, and verified the results.

## Licence

MIT
