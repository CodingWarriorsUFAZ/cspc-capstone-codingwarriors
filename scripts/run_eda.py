"""Step 1 - Exploratory data analysis.

Outputs
  results/tables/data_quality.csv     every battery in the raw file
  results/tables/battery_summary.csv  the four analysed batteries
  results/figures/fig1_capacity.png   capacity and SOH vs cycle
"""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.common import (FIG_DIR, TABLE_DIR, ensure_output_dirs,
                            load_config, load_selected, parse_args)
from src.data import battery_arrays, quality_table
from src.plotting import (BATTERY_COLORS, BATTERY_MARKERS, GREY,
                          SINGLE_COLUMN_WIDTH, save, setup_style)
from src.rul import observed_eol, threshold_ah


def battery_summary(df, config):
    rows = []
    for battery in config["batteries"]:
        cycle, x, soh, cap, c0 = battery_arrays(df, battery)
        row = {"battery_id": battery, "n_cycles": len(cycle),
               "initial_capacity_Ah": c0, "final_capacity_Ah": cap[-1],
               "fade_percent": 100 * (1 - cap[-1] / c0),
               "max_upward_jump_Ah": max(0.0, (cap[1:] - cap[:-1]).max())}
        for t in config["eol_thresholds"]:
            thr = threshold_ah(t["kind"], t["value"], c0)
            eol = observed_eol(cycle, cap, thr)
            row[f"observed_eol_{t['key']}"] = eol if eol is not None else (
                f">{cycle[-1]}")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_capacity(df, config, path):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_WIDTH, 4.2),
                                   sharex=True)
    for battery in config["batteries"]:
        cycle, x, soh, cap, c0 = battery_arrays(df, battery)
        style = dict(color=BATTERY_COLORS[battery], lw=1.1,
                     marker=BATTERY_MARKERS[battery], ms=2.2, markevery=15,
                     label=battery)
        ax1.plot(cycle, cap, **style)
        ax2.plot(cycle, soh, **style)
    ax1.axhline(1.4, color=GREY, ls="--", lw=0.9)
    ax1.text(2, 1.39, "EOL threshold 1.4 Ah (NASA)", color=GREY,
             fontsize=6.5, va="top")
    ax2.axhline(0.8, color=GREY, ls="--", lw=0.9)
    ax2.text(2, 0.795, "80% of $C_0$", color=GREY,
             fontsize=6.5, va="top")
    ax1.set_ylabel("Discharge capacity (Ah)")
    ax2.set_ylabel("State of health $C/C_0$ (–)")
    ax2.set_xlabel("Cycle number")
    ax1.set_title("(a) Measured capacity", loc="left")
    ax2.set_title("(b) Normalised capacity (SOH)", loc="left")
    ax2.legend(ncol=2, frameon=False, loc="lower left",
               handlelength=1.8, columnspacing=0.8)
    save(fig, path)


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    raw, df = load_selected(config)

    quality = quality_table(raw)
    quality["analysed"] = quality["battery_id"].isin(config["batteries"])
    quality.to_csv(TABLE_DIR / "data_quality.csv", index=False)

    summary = battery_summary(df, config)
    summary.to_csv(TABLE_DIR / "battery_summary.csv", index=False)
    print(summary.to_string(index=False))

    plot_capacity(df, config, FIG_DIR / "fig1_capacity.png")


if __name__ == "__main__":
    main()
