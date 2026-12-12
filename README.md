# FSDEM: Feature Selection Dynamic Evaluation Metric

FSDEM is a novel evaluation metric designed to address the limitations of existing metrics in the field of feature selection. It provides a dynamic approach to evaluate both the performance and stability of feature selection algorithms.

## What's New in 1.1.0

- **Faster stability**: `stability()` evaluates the derivative in one vectorised call instead of one call per number of features. Results are identical to 1.0.4 and the computation is several hundred times faster (about 400 times over 2,000 features, 700 times over 20,000).
- **NumPy 2 support**: `fsdem()` uses `np.trapezoid` (`np.trapz` no longer exists in recent NumPy) and falls back to `np.trapz` on NumPy 1.x.
- `approx_func()` converts the observations to arrays once.

## Installation

You can install the package using pip:

```bash
pip install fsdem
```

## Usage

Here, you can see an example of how to use fsdem:

```python
from fsdem import approx_func, fsdem, stability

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
```

| Function | Description |
| :--- | :--- |
| **`approx_func(x, y)`** | Returns `(f, df)`: the piecewise linear interpolation of the observations `y` at numbers of features `x`, and its central-difference derivative. Both accept scalars or arrays. |
| **`fsdem(f, start, end, n=1000)`** | FSDEM score: the mean of `f` over `[start, end]`, integrated with the trapezoidal rule on `n` points. |
| **`stability(df, start, end)`** | Stability score: the mean of `df` over the integers `start, ..., end`. A `df` that only accepts scalars also works. |

### Citation

If you use FSDEM in your research, please cite the original paper:

```
@inproceedings{rajabinasab2024fsdem,
  title={A Dynamic Evaluation Metric for Feature Selection},
  author={Rajabinasab, Muhammad and Lautrup, Anton D. and Hyrup, Tobias and Zimek, Arthur},
  booktitle={International Conference on Similarity Search and Applications (SISAP 2024)},
  pages={65--72},
  year={2024},
  organization={Springer}
}
```
