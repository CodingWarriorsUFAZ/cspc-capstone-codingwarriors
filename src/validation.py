"""Fitting on all data, and the two prediction tasks.

IMPORTANT: we never split individual cycles at random.  Neighbouring cycles of
one battery are almost identical, so a random row split would let the model
"see" the test battery during training (data leakage) and give falsely good
scores.  Instead:

* Task A - future of a KNOWN battery: train on the first part of that
  battery's life (a time split), predict the rest.
* Task B - an UNSEEN battery: leave-one-battery-out.  Train on all cycles of
  the other batteries, predict the whole life of the held-out one.  The only
  thing used from the held-out battery is its first measured capacity C0,
  which is known as soon as the battery is put in service.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.data import battery_arrays
from src.metrics import all_metrics
from src.models import MODEL_NAMES, fit_model, predict


def _param_columns(fit):
    return {f"param_{name}": float(value)
            for name, value in zip(fit["param_names"], fit["params"])}


def lag1_autocorrelation(residuals):
    """Correlation between each residual and the next one.

    Close to 0 -> residuals look like independent noise.
    Close to 1 -> residuals come in long runs, i.e. the model misses some
    systematic structure (here: capacity regeneration after rest periods).
    """
    r = np.asarray(residuals, dtype=float)
    return float(np.corrcoef(r[:-1], r[1:])[0, 1])


def fit_all_data(df, battery_ids, model_names=MODEL_NAMES):
    """Describe each battery: fit every model to ALL of its cycles.

    This answers "can a model describe the curve?" (goodness of fit).  It says
    nothing yet about prediction.
    Returns (summary table, residual table).
    """
    summary, residual_rows = [], []
    for battery in battery_ids:
        cycle, x, soh, cap, c0 = battery_arrays(df, battery)
        for name in model_names:
            fit = fit_model(name, x, soh)
            pred = predict(name, fit["params"], x)
            res = soh - pred
            shapiro_p = stats.shapiro(res).pvalue
            summary.append({"battery_id": battery, "model": name,
                            "n_points": len(x), **_param_columns(fit),
                            **{f"{k}_soh": v for k, v in
                               all_metrics(soh, pred).items()},
                            "rmse_Ah": c0 * all_metrics(soh, pred)["rmse"],
                            "shapiro_p": shapiro_p,
                            "lag1_autocorr": lag1_autocorrelation(res)})
            residual_rows.append(pd.DataFrame({
                "battery_id": battery, "model": name, "cycle": cycle,
                "soh": soh, "soh_pred": pred, "residual": res}))
    return pd.DataFrame(summary), pd.concat(residual_rows, ignore_index=True)
