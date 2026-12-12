"""Step 4 - Task B: predict an UNSEEN battery (leave-one-battery-out).

Outputs
  results/tables/task_b_metrics.csv
  results/tables/task_b_predictions.csv
  results/figures/fig4_task_b.png
"""

import matplotlib.pyplot as plt

from scripts.common import (FIG_DIR, TABLE_DIR, ensure_output_dirs,
                            load_config, load_selected, parse_args)
from src.plotting import (BATTERY_COLORS, DOUBLE_COLUMN_WIDTH, GREY,
                          MODEL_COLORS, save, setup_style)
from src.validation import task_b_unseen_battery

SHOWN_MODEL = "exponential"


def plot_task_b(predictions, batteries, path):
    setup_style()
    fig, axes = plt.subplots(1, len(batteries),
                             figsize=(DOUBLE_COLUMN_WIDTH, 2.1),
                             sharey=True)
    for ax, battery in zip(axes, batteries):
        p = predictions[(predictions.test_battery == battery) &
                        (predictions.model == SHOWN_MODEL)]
        ax.fill_between(p.cycle, p.capacity_lower, p.capacity_upper,
                        color=MODEL_COLORS[SHOWN_MODEL], alpha=0.18, lw=0,
                        label="range of single-battery fits")
        ax.plot(p.cycle, p.capacity, "o", ms=1.8,
                color=BATTERY_COLORS[battery], label="measured (unseen)")
        ax.plot(p.cycle, p.capacity_pred, "--", color="black", lw=1.2,
                label=f"{SHOWN_MODEL}, pooled fit")
        ax.axhline(1.4, color=GREY, ls=":", lw=0.9)
        ax.set_title(f"held out: {battery}", loc="left")
        ax.set_xlabel("Cycle number")
    axes[0].set_ylabel("Capacity (Ah)")
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout(w_pad=0.6)
    save(fig, path)


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    _, df = load_selected(config)

    metrics, predictions, _ = task_b_unseen_battery(df, config["batteries"])
    metrics.to_csv(TABLE_DIR / "task_b_metrics.csv", index=False)
    predictions.to_csv(TABLE_DIR / "task_b_predictions.csv", index=False)
    print(metrics[["test_battery", "model", "rmse_Ah", "mae_Ah", "r2_soh"]]
          .round(4).to_string(index=False))

    plot_task_b(predictions, config["batteries"],
                FIG_DIR / "fig4_task_b.png")


if __name__ == "__main__":
    main()
