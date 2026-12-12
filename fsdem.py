import numpy as np

# np.trapz was renamed to np.trapezoid in NumPy 2.0 and later removed.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def approx_func(x, y):
    """Piecewise linear interpolant f of the observations (x, y) and its central-difference derivative df."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_max = x.max()

    def f(x_val):
        if np.max(x_val) >= x_max + 1:
            raise ValueError("x is larger than max observed value.")
        return np.interp(x_val, x, y)

    def df(x_val):
        if np.max(x_val) > x_max:
            raise ValueError("x is larger than max observed value.")
        h = 1e-7
        x_val = np.asarray(x_val, dtype=float)
        return (f(x_val + h) - f(x_val - h)) / (2 * h)

    return f, df


def fsdem(f, start, end, n=1000):
    """Mean of f over [start, end] (trapezoidal rule on n points)."""
    x_values = np.linspace(start, end, n)
    y_values = f(x_values)
    area = _trapezoid(y_values, x_values)
    return area / (end - start)


def stability(dx, start, end):
    """Mean of dx over the integers start, start + 1, ..., end."""
    xs = start + np.arange(end - start + 1)
    try:
        vals = np.asarray(dx(xs), dtype=float)  # one vectorised call
        if vals.shape != xs.shape:
            raise TypeError
    except (TypeError, ValueError):  # dx that only accepts scalars (range errors recur below)
        vals = np.array([dx(x) for x in xs.tolist()], dtype=float)
    # Sequential sum, as in the original loop, so results are unchanged.
    return np.cumsum(vals)[-1] / len(xs)


'''
USAGE:
1. Use different observations of the metric you desire and its corresponding values for the number of features to approximate a function and its derivatives using the approx_func function.
2. Use the fsdem function to calculate the FSDEM score of the algorithm over the range between start and end.
3. Use the stability function to calculate the stability score of the algorithm over the range between start and end.

Example:
# Observations of the metric and corresponding number of features
x = [1, 2, 3, 4, 5]
y = [0.1, 0.4, 0.6, 0.8, 0.9]

# Approximate the function and its derivative
f, df = approx_func(x, y)

# Calculate FSDEM score
fsdem_score = fsdem(f, start=1, end=5)
print("FSDEM Score:", fsdem_score)

# Calculate stability score
stability_score = stability(df, start=1, end=5)
print("Stability Score:", stability_score)
'''
