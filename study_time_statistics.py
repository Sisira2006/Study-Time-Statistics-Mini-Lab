"""
Study-time Statistics Mini-Lab
Data: self-created synthetic paired observations (8 days).
No external dataset is required.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).parent
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def gradient_descent(x, y, learning_rate, iterations=500):
    """Fit y = w*x + b using mean squared error and batch gradient descent."""
    w, b = 0.0, 0.0
    n = len(x)
    losses = []
    for _ in range(iterations):
        prediction = w * x + b
        error = prediction - y
        dw = (2 / n) * np.dot(error, x)
        db = (2 / n) * np.sum(error)
        w -= learning_rate * dw
        b -= learning_rate * db
        losses.append(float(np.mean((w * x + b - y) ** 2)))
    return w, b, losses

def safe_correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def main():
    # Basic descriptive statistics
    mean = np.mean(study_hours)
    median = np.median(study_hours)
    pop_var = np.var(study_hours, ddof=0)
    sample_var = np.var(study_hours, ddof=1)
    pop_std = np.std(study_hours, ddof=0)
    sample_std = np.std(study_hours, ddof=1)

    # Vector dot product and paired-data covariance/correlation
    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    dot = np.dot(vector_a, vector_b)
    covariance_matrix = np.cov(study_hours, quiz_marks, ddof=1)
    covariance = covariance_matrix[0, 1]
    correlation = safe_correlation(study_hours, quiz_marks)

    # Gradient descent comparison: standardize hours for stable learning rates.
    x = (study_hours - np.mean(study_hours)) / np.std(study_hours)
    y_mean = np.mean(quiz_marks)
    y_scale = np.std(quiz_marks)
    y = (quiz_marks - y_mean) / y_scale
    results = {}
    for rate in (0.01, 0.1):
        w, b, losses = gradient_descent(x, y, rate)
        results[rate] = (w, b, losses)

    # Outlier sensitivity test
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0

    # Constant-vector correlation safety test
    constant_hours = np.array([5.0] * 8)
    constant_corr = safe_correlation(constant_hours, quiz_marks)

    lines = []
    lines.append("STUDY-TIME STATISTICS MINI-LAB")
    lines.append("=" * 38)
    lines.append(f"Study hours: {study_hours.tolist()}")
    lines.append(f"Quiz marks:  {quiz_marks.tolist()}")
    lines.append("")
    lines.append("DESCRIPTIVE STATISTICS (study hours)")
    lines.append(f"Mean: {mean:.4f}")
    lines.append(f"Median: {median:.4f}")
    lines.append(f"Population variance (divide by N): {pop_var:.4f}")
    lines.append(f"Sample variance (divide by N-1): {sample_var:.4f}")
    lines.append(f"Population standard deviation: {pop_std:.4f}")
    lines.append(f"Sample standard deviation: {sample_std:.4f}")
    lines.append("")
    lines.append("VECTOR AND PAIRED-DATA CALCULATIONS")
    lines.append(f"Dot product [1,2,3] · [4,5,6]: {dot:.4f}")
    lines.append(f"Sample covariance (hours, marks): {covariance:.4f}")
    lines.append(f"Pearson correlation (hours, marks): {correlation:.4f}")
    lines.append("")
    lines.append("GRADIENT DESCENT (500 iterations; standardized data)")
    for rate, (w, b, losses) in results.items():
        lines.append(f"Learning rate {rate}: final MSE loss = {losses[-1]:.8f}; w={w:.6f}; b={b:.6f}")
    lines.append("")
    lines.append("OUTLIER TEST (last study-hour value changed from 5 to 25)")
    lines.append(f"Original mean={mean:.4f}, variance(population)={pop_var:.4f}, median={median:.4f}")
    lines.append(f"Outlier mean={np.mean(outlier_hours):.4f}, variance(population)={np.var(outlier_hours):.4f}, median={np.median(outlier_hours):.4f}")
    lines.append("")
    lines.append("CONSTANT VECTOR TEST")
    lines.append(f"Constant hours: {constant_hours.tolist()}")
    lines.append(f"Standard deviation: {np.std(constant_hours):.4f}")
    lines.append(f"Correlation with quiz marks: {constant_corr} (undefined because standard deviation is zero)")
    lines.append("")
    lines.append("OBSERVATIONS")
    lines.append("- The 0.1 learning rate reduces loss faster initially; after 500 iterations both rates reach nearly the same final loss.")
    lines.append("- Replacing 5 hours with 25 hours increases the mean and variance sharply, while the median changes much less.")
    lines.append("- Correlation is positive, but it describes association and does not prove that study time causes higher marks.")
    lines.append("- A constant vector has zero standard deviation, so Pearson correlation is undefined; the script returns None instead of dividing by zero.")
    output = "\n".join(lines) + "\n"
    (OUT / "actual_output.txt").write_text(output, encoding="utf-8")
    print(output)

    # Loss plot
    plt.figure(figsize=(8, 5))
    for rate, (_, _, losses) in results.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

if __name__ == "__main__":
    main()
