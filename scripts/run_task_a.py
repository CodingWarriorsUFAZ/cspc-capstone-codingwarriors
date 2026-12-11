"""Step 3 - Task A: predict the future of a KNOWN battery (time split).

Outputs
  results/tables/task_a_metrics.csv
  results/tables/task_a_predictions.csv
  results/figures/fig3_task_a.png
"""

import matplotlib.pyplot as plt

from scripts.common import (FIG_DIR, TABLE_DIR, ensure_output_dirs,
                            load_config, load_selected, parse_args)
from src.models import MODEL_NAMES
from src.plotting import (GREY, MODEL_COLORS, MODEL_STYLES,
                          SINGLE_COLUMN_WIDTH, save, setup_style)
from src.validation import task_a_known_battery


def plot_task_a(metrics, predictions, battery, fraction, path):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_WIDTH, 4.2))

    # (a) one example: train on the first half, extrapolate the rest
    p = predictions[(predictions.battery_id == battery) &
                    (predictions.train_fraction == fraction)]
    first = p[p.model == MODEL_NAMES[0]]
    ax1.plot(first.cycle[first.is_train], first.capacity[first.is_train],
             "o", ms=2.2, color="black", label="training data")
    ax1.plot(first.cycle[~first.is_train], first.capacity[~first.is_train],
             "o", ms=2.2, color=GREY, alpha=0.6, label="test data (hidden)")
    for name in MODEL_NAMES:
        q = p[p.model == name]
        ax1.plot(q.cycle, q.capacity_pred, MODEL_STYLES[name],
                 color=MODEL_COLORS[name], label=name)
    split = first.cycle[first.is_train].max()
    ax1.axvline(split + 0.5, color="black", lw=0.6)
    ax1.set_ylim(first.capacity.min() - 0.15, first.capacity.max() + 0.05)
    ax1.set_xlabel("Cycle number")
    ax1.set_ylabel("Capacity (Ah)")
    ax1.set_title(f"(a) {battery}, trained on first {int(fraction*100)}%",
                  loc="left")
    ax1.legend(frameon=False, fontsize=6.3, ncol=2, loc="lower left")

    # (b) error on the hidden part vs how much history the model saw
    mean_rmse = (metrics.groupby(["train_fraction", "model"])["rmse_Ah"]
                 .mean().unstack())
    for name in MODEL_NAMES:
        ax2.plot(100 * mean_rmse.index, mean_rmse[name], MODEL_STYLES[name],
                 marker="o", ms=3.5, color=MODEL_COLORS[name], label=name)
    ax2.set_xlabel("Training data: first % of each battery's cycles")
    ax2.set_ylabel("Test RMSE (Ah)\nmean of 4 batteries")
    ax2.set_title("(b) Extrapolation error on the hidden cycles", loc="left")
    ax2.set_xticks(100 * mean_rmse.index)
    ax2.set_ylim(bottom=0)
    ax2.legend(frameon=False, ncol=2)
    fig.tight_layout(h_pad=1.2)
    save(fig, path)


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    _, df = load_selected(config)

    metrics, predictions, _ = task_a_known_battery(
        df, config["batteries"], config["train_fractions"])
    metrics.to_csv(TABLE_DIR / "task_a_metrics.csv", index=False)
    predictions.to_csv(TABLE_DIR / "task_a_predictions.csv", index=False)
    print(metrics.groupby(["train_fraction", "model"])[["rmse_Ah", "mae_Ah"]]
          .mean().round(4).to_string())

    plot_task_a(metrics, predictions, config["example_battery"],
                config["rul_task_a_fraction"], FIG_DIR / "fig3_task_a.png")


if __name__ == "__main__":
    main()
