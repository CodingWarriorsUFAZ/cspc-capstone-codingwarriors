"""Step 2 - Fit every model to ALL cycles of each battery (goodness of fit).

Outputs
  results/tables/fit_all_data.csv    parameters + RMSE/MAE/R2 + residual checks
  results/tables/residuals.csv       residual of every point
  results/figures/fig2_fits.png      example battery: fits and residuals
"""

import matplotlib.pyplot as plt

from scripts.common import (FIG_DIR, TABLE_DIR, ensure_output_dirs,
                            load_config, load_selected, parse_args)
from src.data import battery_arrays
from src.models import MODEL_NAMES
from src.plotting import (GREY, MODEL_COLORS, MODEL_STYLES,
                          SINGLE_COLUMN_WIDTH, save, setup_style)
from src.validation import fit_all_data


def plot_fits(df, residuals, battery, path):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(SINGLE_COLUMN_WIDTH, 3.9), sharex=True,
        gridspec_kw={"height_ratios": [2, 1.3]})
    cycle, x, soh, cap, c0 = battery_arrays(df, battery)
    ax1.plot(cycle, soh, "o", color=GREY, ms=2.2, alpha=0.7,
             label="measured")
    for name in MODEL_NAMES:
        r = residuals[(residuals.battery_id == battery) &
                      (residuals.model == name)]
        ax1.plot(r.cycle, r.soh_pred, MODEL_STYLES[name],
                 color=MODEL_COLORS[name], label=name)
        ax2.plot(r.cycle, r.residual, MODEL_STYLES[name],
                 color=MODEL_COLORS[name], lw=1.0)
    ax2.axhline(0, color="black", lw=0.6)
    ax1.set_ylabel("SOH $C/C_0$ (–)")
    ax2.set_ylabel("Residual (–)")
    ax2.set_xlabel("Cycle number")
    ax1.set_title(f"(a) {battery}: models fitted to all cycles", loc="left")
    ax2.set_title("(b) Residuals = measured − fitted", loc="left")
    ax1.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, path)


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    _, df = load_selected(config)

    summary, residuals = fit_all_data(df, config["batteries"])
    summary.to_csv(TABLE_DIR / "fit_all_data.csv", index=False)
    residuals.to_csv(TABLE_DIR / "residuals.csv", index=False)
    print(summary[["battery_id", "model", "rmse_Ah", "r2_soh", "shapiro_p",
                   "lag1_autocorr"]].round(4).to_string(index=False))

    plot_fits(df, residuals, config["example_battery"],
              FIG_DIR / "fig2_fits.png")


if __name__ == "__main__":
    main()
