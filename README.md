# Week 02 – Mathematics & Statistics for Machine Learning

## Contents
- `study_time_statistics.py` – independent mini-lab: descriptive statistics, vector operations, covariance/correlation, gradient descent, outlier and constant-vector tests.
- `walkthrough_reproduction.py` – reproduces the basic calculations with the sample paired values supplied in the task brief.
- `actual_output.txt` – captured output from running the independent script.
- `loss_vs_iteration.png` – generated plot of loss against iteration.

## Requirements
- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:
```bash
python -m pip install numpy matplotlib
```

Run from this folder:
```bash
python walkthrough_reproduction.py
python study_time_statistics.py
```

## Data provenance
The eight paired observations are a self-created synthetic example based on the values supplied in the task clarification. No external file or third-party dataset is used.

## Calculation conventions
- Population variance and standard deviation use `ddof=0` (divide by N).
- Sample variance and standard deviation use `ddof=1` (divide by N−1).
- Covariance is reported as sample covariance (`ddof=1`).
- Pearson correlation is computed for paired study-hour and quiz-mark observations. Correlation indicates association only; it does not establish causation.
- Gradient descent minimizes mean squared error for a simple linear model. Study hours and quiz marks are standardized before training so both requested learning rates (0.01 and 0.1) can be compared stably.

## Key observations
1. The learning rate 0.1 reduces loss faster initially; after 500 iterations both rates reach nearly the same final loss.
2. Changing the final study-hour value from 5 to 25 increases the mean and variance substantially, while the median is less affected. This illustrates the sensitivity of mean and variance to an outlier.
3. For a constant vector, standard deviation is zero and Pearson correlation is undefined. The script handles this case by returning `None` rather than dividing by zero.

## Walkthrough note
The Sheet 3 file itself was not present with the materials available for this task. The walkthrough reproduction therefore uses the eight paired sample values explicitly provided in the task clarification. If the original Sheet 3 contains different inputs or code, replace the arrays in `walkthrough_reproduction.py` with those exact supplied values and rerun it.
