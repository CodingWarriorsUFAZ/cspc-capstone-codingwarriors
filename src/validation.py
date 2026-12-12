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


def task_a_known_battery(df, battery_ids, fractions,
                         model_names=MODEL_NAMES):
    """Task A: train on the first `fraction` of a battery's cycles, predict rest.

    Returns (metrics table, predictions table, fits list).  `fits` keeps the
    fitted parameters so that the RUL step can reuse them.
    """
    metric_rows, pred_rows, fits = [], [], []
    for battery in battery_ids:
        cycle, x, soh, cap, c0 = battery_arrays(df, battery)
        for fraction in fractions:
            n_train = int(round(fraction * len(x)))
            train, test = slice(0, n_train), slice(n_train, None)
            for name in model_names:
                fit = fit_model(name, x[train], soh[train])
                pred = predict(name, fit["params"], x)
                m = all_metrics(soh[test], pred[test])
                metric_rows.append({
                    "battery_id": battery, "train_fraction": fraction,
                    "model": name, "n_train": n_train,
                    "n_test": len(x) - n_train,
                    "last_train_cycle": int(cycle[n_train - 1]),
                    **_param_columns(fit),
                    "rmse_soh": m["rmse"], "mae_soh": m["mae"],
                    "r2_soh": m["r2"], "rmse_Ah": c0 * m["rmse"],
                    "mae_Ah": c0 * m["mae"]})
                pred_rows.append(pd.DataFrame({
                    "battery_id": battery, "train_fraction": fraction,
                    "model": name, "cycle": cycle, "capacity": cap,
                    "capacity_pred": c0 * pred,
                    "is_train": np.arange(len(x)) < n_train}))
                fits.append({"battery_id": battery, "train_fraction": fraction,
                             "last_train_cycle": int(cycle[n_train - 1]),
                             "c0": c0, "first_cycle": int(cycle[0]), **fit})
    return (pd.DataFrame(metric_rows), pd.concat(pred_rows, ignore_index=True),
            fits)


def task_b_unseen_battery(df, battery_ids, model_names=MODEL_NAMES):
    """Task B: leave-one-battery-out (LOBO) prediction.

    For each held-out battery:
    * pooled fit  : one model fitted to all cycles of the other batteries
                    together -> the prediction we evaluate;
    * individual fits: the same model fitted to each training battery alone;
                    the spread of their predictions shows how much the answer
                    depends on which battery we learned from (a simple,
                    honest uncertainty band - not a statistical interval);
    * baseline    : "no fade" (SOH stays 1).  Any useful model must beat it.

    Returns (metrics table, predictions table, fits list).
    """
    metric_rows, pred_rows, fits = [], [], []
    for test_battery in battery_ids:
        train_batteries = [b for b in battery_ids if b != test_battery]
        cycle, x, soh, cap, c0 = battery_arrays(df, test_battery)

        x_train = np.concatenate([battery_arrays(df, b)[1]
                                  for b in train_batteries])
        y_train = np.concatenate([battery_arrays(df, b)[2]
                                  for b in train_batteries])

        candidates = {name: fit_model(name, x_train, y_train)
                      for name in model_names}
        for name, fit in candidates.items():
            pred = predict(name, fit["params"], x)
            # battery_arrays(...)[1:3] is (x, soh) of one training battery
            individual_params = [
                fit_model(name, *battery_arrays(df, b)[1:3])["params"]
                for b in train_batteries]
            individual = np.array([predict(name, p, x)
                                   for p in individual_params])
            m = all_metrics(soh, pred)
            metric_rows.append({"test_battery": test_battery, "model": name,
                                "train_batteries": "+".join(train_batteries),
                                **_param_columns(fit),
                                "rmse_soh": m["rmse"], "mae_soh": m["mae"],
                                "r2_soh": m["r2"], "rmse_Ah": c0 * m["rmse"],
                                "mae_Ah": c0 * m["mae"]})
            pred_rows.append(pd.DataFrame({
                "test_battery": test_battery, "model": name, "cycle": cycle,
                "capacity": cap, "capacity_pred": c0 * pred,
                "capacity_lower": c0 * individual.min(axis=0),
                "capacity_upper": c0 * individual.max(axis=0)}))
            fits.append({"test_battery": test_battery, "c0": c0,
                         "first_cycle": int(cycle[0]),
                         "individual_params": individual_params,
                         **fit})

        no_fade = np.ones_like(soh)
        m = all_metrics(soh, no_fade)
        metric_rows.append({"test_battery": test_battery,
                            "model": "baseline_no_fade",
                            "train_batteries": "+".join(train_batteries),
                            "rmse_soh": m["rmse"], "mae_soh": m["mae"],
                            "r2_soh": m["r2"], "rmse_Ah": c0 * m["rmse"],
                            "mae_Ah": c0 * m["mae"]})
    return (pd.DataFrame(metric_rows), pd.concat(pred_rows, ignore_index=True),
            fits)
