"""Step 5 - End of life (EOL) and remaining useful life (RUL).

For every EOL threshold in config.yaml and every battery:
* observed EOL from the measurements (or "censored" if never reached);
* Task B: EOL predicted for the unseen battery at its first cycle, by the
  model trained on the other three batteries (+ the range given by the
  single-battery fits);
* Task A: RUL predicted at mid-life (after `rul_task_a_fraction` of the
  cycles) by the model fitted to that battery's own history.

Output
  results/tables/rul.csv
"""

import numpy as np
import pandas as pd

from scripts.common import (TABLE_DIR, ensure_output_dirs, load_config,
                            load_selected, parse_args)
from src.data import battery_arrays
from src.rul import observed_eol, predicted_eol, threshold_ah
from src.validation import task_a_known_battery, task_b_unseen_battery


def rul_table(df, config):
    _, _, fits_b = task_b_unseen_battery(df, config["batteries"])
    _, _, fits_a = task_a_known_battery(df, config["batteries"],
                                        [config["rul_task_a_fraction"]])
    rows = []
    for t in config["eol_thresholds"]:
        for battery in config["batteries"]:
            cycle, x, soh, cap, c0 = battery_arrays(df, battery)
            thr = threshold_ah(t["kind"], t["value"], c0)
            obs = observed_eol(cycle, cap, thr)
            base = {"threshold": t["key"], "threshold_Ah": thr,
                    "battery_id": battery, "observed_eol": obs,
                    "last_measured_cycle": int(cycle[-1]),
                    "censored": obs is None}

            for fit in [f for f in fits_b if f["test_battery"] == battery]:
                pred = predicted_eol(fit["model"], fit["params"], c0,
                                     fit["first_cycle"], thr)
                singles = [predicted_eol(fit["model"], p, c0,
                                         fit["first_cycle"], thr)
                           for p in fit["individual_params"]]
                singles = [s for s in singles if s is not None]
                rows.append({**base, "task": "B_unseen", "model": fit["model"],
                             "prediction_cycle": fit["first_cycle"],
                             "already_reached": False,
                             "predicted_eol": pred,
                             "single_fit_eol_min": min(singles, default=None),
                             "single_fit_eol_max": max(singles, default=None)})

            for fit in [f for f in fits_a if f["battery_id"] == battery]:
                now = fit["last_train_cycle"]
                pred = predicted_eol(fit["model"], fit["params"], c0,
                                     fit["first_cycle"], thr)
                rows.append({**base, "task": "A_known", "model": fit["model"],
                             "prediction_cycle": now, "predicted_eol": pred,
                             "already_reached": obs is not None and obs <= now})

    out = pd.DataFrame(rows)
    # Errors only where both observed and predicted EOL exist.
    ok = out["observed_eol"].notna() & out["predicted_eol"].notna()
    out["eol_error_cycles"] = np.where(
        ok, out["predicted_eol"] - out["observed_eol"], np.nan)
    # A Task A prediction is only meaningful if the battery had NOT yet
    # reached EOL at the prediction point.
    out["valid"] = ~out["already_reached"].astype(bool)
    out["observed_rul"] = out["observed_eol"] - out["prediction_cycle"]
    out["predicted_rul"] = out["predicted_eol"] - out["prediction_cycle"]
    return out


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    _, df = load_selected(config)

    table = rul_table(df, config)
    table.to_csv(TABLE_DIR / "rul.csv", index=False)
    print(table[["threshold", "task", "battery_id", "model", "observed_eol",
                 "predicted_eol", "eol_error_cycles"]].to_string(index=False))


if __name__ == "__main__":
    main()
