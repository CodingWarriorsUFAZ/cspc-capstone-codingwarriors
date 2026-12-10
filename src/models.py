"""Capacity-fade models and how we fit them.

Every model describes the state of health  s = C / C0  as a function of the
number of cycles elapsed, x (x = 0 at the first measured cycle).  All models
satisfy s(0) = 1 by construction, because s is defined relative to the first
cycle.

To keep the fitted numbers of order one (which helps the optimiser), the
models use u = x / 100, i.e. "hundreds of cycles".  A rate of 0.2 therefore
means "per 100 cycles".

    linear       s = 1 - a u                   constant fade per cycle
    exponential  s = exp(-k u)                 fade proportional to what is
                                               left (first-order law, the
                                               same as the PW2-B kinetics lab)
    power        s = 1 - a u^z                 fade that slows (z < 1) or
                                               speeds up (z > 1) over time
    quadratic    s = 1 - a u - b u^2           flexible polynomial; used to
                                               show over-fitting in prediction

Fitting = choosing the parameters that minimise the sum of squared errors
(SSE) with scipy.optimize.minimize (SLSQP, with bounds), exactly the method
of Lecture 2 / PW2 Lab B.
"""

import warnings

import numpy as np
from scipy.optimize import minimize

SCALE = 100.0  # cycles per model "time unit"


def _linear(u, p):
    return 1.0 - p[0] * u


def _exponential(u, p):
    return np.exp(-p[0] * u)


def _power(u, p):
    return 1.0 - p[0] * u ** p[1]


def _quadratic(u, p):
    return 1.0 - p[0] * u - p[1] * u ** 2


# For each model: the function, parameter names, starting guesses (several,
# to avoid a poor local minimum) and bounds that keep parameters physical.
MODELS = {
    "linear": {
        "func": _linear, "params": ["a"],
        "starts": [[0.2]], "bounds": [(0.0, 5.0)],
        "equation": r"$s = 1 - a\,u$",
    },
    "exponential": {
        "func": _exponential, "params": ["k"],
        "starts": [[0.2]], "bounds": [(0.0, 5.0)],
        "equation": r"$s = e^{-k\,u}$",
    },
    "power": {
        "func": _power, "params": ["a", "z"],
        "starts": [[0.2, 1.0], [0.2, 0.5], [0.2, 2.0]],
        "bounds": [(0.0, 5.0), (0.1, 5.0)],
        "equation": r"$s = 1 - a\,u^{z}$",
    },
    "quadratic": {
        "func": _quadratic, "params": ["a", "b"],
        "starts": [[0.2, 0.0]], "bounds": [(-5.0, 5.0), (-5.0, 5.0)],
        "equation": r"$s = 1 - a\,u - b\,u^{2}$",
    },
}

MODEL_NAMES = list(MODELS)


def predict(model_name, params, x):
    """Predicted state of health at cycles-elapsed x."""
    u = np.asarray(x, dtype=float) / SCALE
    return MODELS[model_name]["func"](u, np.asarray(params, dtype=float))


def sse(params, model_name, x, y):
    """Sum of squared errors between model and measured SOH (the objective)."""
    residuals = np.asarray(y) - predict(model_name, params, x)
    return float(np.sum(residuals ** 2))


def fit_model(model_name, x, y):
    """Fit one model to data (x, y) by minimising the SSE.

    Several starting points are tried and the best result is kept.
    Returns a dict with the fitted parameters and the final SSE.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("Need at least 3 paired (x, y) points to fit.")

    spec = MODELS[model_name]
    best = None
    for start in spec["starts"]:
        with warnings.catch_warnings():
            # SLSQP sometimes steps slightly outside a bound and clips the
            # value back; scipy warns about it, but the result is unaffected.
            warnings.filterwarnings("ignore", message="Values in x were "
                                    "outside bounds")
            result = minimize(sse, x0=start, args=(model_name, x, y),
                              method="SLSQP", bounds=spec["bounds"],
                              options={"ftol": 1e-12, "maxiter": 500})
        if best is None or result.fun < best.fun:
            best = result
    if not best.success:
        raise RuntimeError(f"Fit of {model_name} failed: {best.message}")
    return {"model": model_name,
            "params": best.x.copy(),
            "param_names": spec["params"],
            "sse": float(best.fun)}
