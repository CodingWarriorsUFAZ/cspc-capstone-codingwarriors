"""Loading, checking and selecting the battery data.

The raw file has one row per discharge cycle of one battery:

    battery_id, cycle, voltage, temperature, capacity, soh, rul

Facts we verified in the raw file (see README, "Dataset"):
* ``soh`` equals capacity / (capacity of that battery's first row).
* ``rul`` equals (last cycle in the file - current cycle), i.e. the number of
  cycles until the *test stopped*, NOT until an end-of-life threshold.
  We therefore do not use ``rul`` as ground truth; we compute our own EOL.
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["battery_id", "cycle", "voltage", "temperature",
                    "capacity", "soh", "rul"]


def load_raw(path):
    """Read the raw CSV and check that it has the expected structure.

    Raises ValueError if a column is missing, if values are missing, or if a
    (battery, cycle) pair appears twice - all of these would silently break
    the later analysis.
    """
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("The raw data contain missing values.")
    if df.duplicated(["battery_id", "cycle"]).any():
        raise ValueError("Some (battery_id, cycle) pairs are duplicated.")

    # Sort so that every battery's cycles are in increasing order.
    return df.sort_values(["battery_id", "cycle"]).reset_index(drop=True)


def quality_table(df):
    """One row per battery: how much data it has and whether cycles are complete.

    A "gap" is a jump of more than one in the cycle index, i.e. cycles that
    were removed from the file before we received it.
    """
    rows = []
    for battery, g in df.groupby("battery_id"):
        steps = np.diff(g["cycle"].to_numpy())
        rows.append({
            "battery_id": battery,
            "n_rows": len(g),
            "first_cycle": int(g["cycle"].iloc[0]),
            "last_cycle": int(g["cycle"].iloc[-1]),
            "n_gaps": int((steps > 1).sum()),
            "initial_capacity_Ah": g["capacity"].iloc[0],
            "final_capacity_Ah": g["capacity"].iloc[-1],
            "min_capacity_Ah": g["capacity"].min(),
            "mean_temperature_C": g["temperature"].mean(),
        })
    return pd.DataFrame(rows)


def select_batteries(df, battery_ids):
    """Keep only the chosen batteries and add the columns used by the models.

    Added columns
    -------------
    x       : cycles elapsed since the battery's first cycle (0, 1, 2, ...).
              Every model is written in terms of x so that x = 0 is "new".
    soh_calc: capacity / initial capacity, recomputed by us (equals ``soh``).
    c0      : the battery's initial capacity in Ah.
    """
    out = df[df["battery_id"].isin(battery_ids)].copy()
    found = set(out["battery_id"])
    absent = [b for b in battery_ids if b not in found]
    if absent:
        raise ValueError(f"Batteries not found in the data: {absent}")

    first_cycle = out.groupby("battery_id")["cycle"].transform("first")
    out["c0"] = out.groupby("battery_id")["capacity"].transform("first")
    out["x"] = out["cycle"] - first_cycle
    out["soh_calc"] = out["capacity"] / out["c0"]
    return out.reset_index(drop=True)


def battery_arrays(df, battery_id):
    """Return (cycle, x, soh, capacity, c0) as NumPy arrays for one battery."""
    g = df[df["battery_id"] == battery_id]
    if g.empty:
        raise ValueError(f"No rows for battery {battery_id}")
    return (g["cycle"].to_numpy(), g["x"].to_numpy(dtype=float),
            g["soh_calc"].to_numpy(), g["capacity"].to_numpy(),
            float(g["c0"].iloc[0]))
