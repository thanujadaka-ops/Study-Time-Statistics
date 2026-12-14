"""
Week 02 Practical Assignment: Mathematics & Statistics for Machine Learning
Study-time statistics using a self-created synthetic dataset.
Run: python src/study_statistics.py
"""
from pathlib import Path
import math
import statistics
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]
vector_a = [1, 2, 3]
vector_b = [4, 5, 6]


def mean(values):
    return sum(values) / len(values)


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def population_variance(values):
    avg = mean(values)
    return sum((x - avg) ** 2 for x in values) / len(values)


def sample_variance(values):
    if len(values) < 2:
        raise ValueError("Sample variance requires at least two observations.")
    avg = mean(values)
    return sum((x - avg) ** 2 for x in values) / (len(values) - 1)


def standard_deviation(values, sample=False):
    variance = sample_variance(values) if sample else population_variance(values)
    return math.sqrt(variance)


def dot_product(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")
    return sum(x * y for x, y in zip(a, b))


def covariance(x, y, sample=False):
    if len(x) != len(y):
        raise ValueError("Paired lists must have the same length.")
    if len(x) < (2 if sample else 1):
        raise ValueError("Not enough observations.")
    x_bar, y_bar = mean(x), mean(y)
    divisor = len(x) - 1 if sample else len(x)
    return sum((a - x_bar) * (b - y_bar) for a, b in zip(x, y)) / divisor


def pearson_correlation(x, y):
    sx, sy = standard_deviation(x), standard_deviation(y)
    if sx == 0 or sy == 0:
        return None  # correlation is undefined when either list is constant
    return covariance(x, y) / (sx * sy)


def gradient_descent(x, y, learning_rate, iterations=300):
    """
    Fit y = w*x + b by minimizing mean squared error.
    x and y are standardized internally for stable, comparable updates.
    Returns the loss history in original mark-squared units.
    """
    x_mean, x_sd = mean(x), standard_deviation(x)
    y_mean, y_sd = mean(y), standard_deviation(y)
    if x_sd == 0 or y_sd == 0:
        raise ValueError("Gradient descent needs non-constant x and y data.")

    xn = [(v - x_mean) / x_sd for v in x]
    yn = [(v - y_mean) / y_sd for v in y]
    w, b = 0.0, 0.0
    losses = []

    for _ in range(iterations):
        predictions = [w * xv + b for xv in xn]
        errors = [pred - actual for pred, actual in zip(predictions, yn)]
        dw = (2 / len(xn)) * sum(err * xv for err, xv in zip(errors, xn))
        db = (2 / len(xn)) * sum(errors)
        w -= learning_rate * dw
        b -= learning_rate * db

        # Convert normalized prediction errors back to mark units.
        normalized_mse = sum(
            (w * xv + b - actual) ** 2 for xv, actual in zip(xn, yn)
        ) / len(xn)
        losses.append(normalized_mse * (y_sd ** 2))
    return losses


def main():
    lines = []
    lines.append("WEEK 02 — STUDY-TIME STATISTICS")
    lines.append("=" * 40)
    lines.append(f"Study hours: {study_hours}")
    lines.append(f"Quiz marks:  {quiz_marks}")
    lines.append("")
    lines.append(f"Mean study hours: {mean(study_hours):.4f}")
    lines.append(f"Median study hours: {median(study_hours):.4f}")
    lines.append(f"Population variance (ddof=0): {population_variance(study_hours):.4f}")
    lines.append(f"Sample variance (ddof=1): {sample_variance(study_hours):.4f}")
    lines.append(f"Population standard deviation: {standard_deviation(study_hours):.4f}")
    lines.append(f"Sample standard deviation: {standard_deviation(study_hours, sample=True):.4f}")
    lines.append("")
    lines.append(f"Dot product {vector_a} · {vector_b}: {dot_product(vector_a, vector_b)}")
    lines.append(f"Population covariance (hours, marks): {covariance(study_hours, quiz_marks):.4f}")
    corr = pearson_correlation(study_hours, quiz_marks)
    lines.append(f"Pearson correlation: {corr:.4f}" if corr is not None else "Pearson correlation: undefined")

    # Outlier experiment: replace 5 study hours with 25.
    outlier_hours = study_hours[:-1] + [25.0]
    lines.append("")
    lines.append("OUTLIER EXPERIMENT (replace 5.0 with 25.0)")
    lines.append(f"Original mean / median: {mean(study_hours):.4f} / {median(study_hours):.4f}")
    lines.append(f"With outlier mean / median: {mean(outlier_hours):.4f} / {median(outlier_hours):.4f}")
    lines.append(f"Original population variance: {population_variance(study_hours):.4f}")
    lines.append(f"With outlier population variance: {population_variance(outlier_hours):.4f}")

    # Constant-vector test.
    constant = [5] * 8
    constant_corr = pearson_correlation(constant, quiz_marks)
    lines.append("")
    lines.append("CONSTANT-VECTOR TEST")
    lines.append(f"Constant vector population standard deviation: {standard_deviation(constant):.4f}")
    lines.append(f"Correlation with constant vector: {constant_corr} (undefined because standard deviation is zero)")

    # Compare two learning rates.
    lr_results = {}
    for lr in (0.01, 0.1):
        lr_results[lr] = gradient_descent(study_hours, quiz_marks, lr, iterations=300)
        lines.append("")
        lines.append(f"Gradient descent learning rate {lr}:")
        lines.append(f"  Initial recorded loss: {lr_results[lr][0]:.6f}")
        lines.append(f"  Final loss after 300 iterations: {lr_results[lr][-1]:.6f}")

    lines.append("")
    lines.append("OBSERVATIONS")
    lines.append("- The larger learning rate (0.1) should reduce loss faster on this standardized example.")
    lines.append("- The outlier increases the mean and variance much more than the median.")
    lines.append("- The correlation describes a positive linear association in this synthetic sample; it does not prove causation.")
    lines.append("- Population variance divides by n; sample variance divides by n - 1.")

    output_text = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "results.txt").write_text(output_text, encoding="utf-8")
    print(output_text)

    plt.figure(figsize=(8, 5))
    for lr, losses in lr_results.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {lr}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (quiz-mark units squared)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
