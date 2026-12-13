"""Step 6 - Turn the result CSVs into LaTeX tables for the paper.

Every number in the paper's tables is written here from the CSV files, so the
paper always matches what the code produced.

Outputs (results/tables/)
  tab_batteries.tex   dataset summary of the four cells
  tab_models.tex      model comparison: fit, Task A, Task B
  tab_unseen.tex      Task B per battery + predicted vs observed EOL
  tab_rul_a.tex       Task A: RUL predicted at mid-life
"""

import pandas as pd

from scripts.common import (TABLE_DIR, ensure_output_dirs, load_config,
                            parse_args)
from src.models import MODEL_NAMES


def fmt_cycle(value):
    """Cycle numbers: integer, or '--' when not reached / not available."""
    return "--" if pd.isna(value) else f"{int(value)}"


def latex_gt(value):
    """'>168' (censored EOL) -> '$>$168' so that LaTeX prints it correctly."""
    return str(value).replace(">", "$>$")


SHORT_NAMES = {"linear": "lin.", "exponential": "exp.", "power": "pow.",
               "quadratic": "quad."}


def write(path, lines):
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")


def table_batteries(config):
    s = pd.read_csv(TABLE_DIR / "battery_summary.csv")
    keys = [t["key"] for t in config["eol_thresholds"]]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Cell & Cycles & $C_0$ (Ah) & $C_\mathrm{end}$ (Ah) & "
             r"Fade (\%) & EOL$_{1.4}$ & EOL$_{80\%}$ \\", r"\midrule"]
    for _, r in s.iterrows():
        lines.append(
            f"{r.battery_id} & {r.n_cycles} & {r.initial_capacity_Ah:.3f} & "
            f"{r.final_capacity_Ah:.3f} & {r.fade_percent:.1f} & "
            f"{latex_gt(r[f'observed_eol_{keys[0]}'])} & "
            f"{latex_gt(r[f'observed_eol_{keys[1]}'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(TABLE_DIR / "tab_batteries.tex", lines)


def table_models(config):
    fit = pd.read_csv(TABLE_DIR / "fit_all_data.csv")
    a = pd.read_csv(TABLE_DIR / "task_a_metrics.csv")
    b = pd.read_csv(TABLE_DIR / "task_b_metrics.csv")
    fractions = config["train_fractions"]

    fit_mean = fit.groupby("model")[["rmse_Ah", "r2_soh",
                                     "lag1_autocorr"]].mean()
    a_mean = a.groupby(["model", "train_fraction"])["rmse_Ah"].mean()
    b_mean = b.groupby("model")[["rmse_Ah", "mae_Ah"]].mean()

    head_a = " & ".join(f"{int(100*f)}\\%" for f in fractions)
    lines = [r"\begin{tabular}{@{}lrrr" + "r" * len(fractions) + r"r@{}}",
             r"\toprule",
             r" & \multicolumn{3}{c}{Fit to all cycles} & "
             fr"\multicolumn{{{len(fractions)}}}{{c}}{{Task A RMSE}} & "
             r"Task B \\",
             fr"\cmidrule(lr){{2-4}}\cmidrule(lr){{5-{4+len(fractions)}}}"
             fr"\cmidrule(l){{{5+len(fractions)}-{5+len(fractions)}}}",
             fr"Model & RMSE & $R^2$ & $\rho_1$ & {head_a} & RMSE \\",
             r"\midrule"]
    for name in MODEL_NAMES:
        task_a = " & ".join(f"{a_mean[(name, f)]:.3f}" for f in fractions)
        lines.append(
            f"{name} & {fit_mean.loc[name, 'rmse_Ah']:.3f} & "
            f"{fit_mean.loc[name, 'r2_soh']:.3f} & "
            f"{fit_mean.loc[name, 'lag1_autocorr']:.2f} & {task_a} & "
            f"{b_mean.loc[name, 'rmse_Ah']:.3f} \\\\")
    lines.append(r"\midrule")
    lines.append("no-fade baseline & & & & " + " & " * (len(fractions) - 1)
                 + f" & {b_mean.loc['baseline_no_fade', 'rmse_Ah']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(TABLE_DIR / "tab_models.tex", lines)


def table_unseen(config, model="exponential"):
    b = pd.read_csv(TABLE_DIR / "task_b_metrics.csv")
    rul = pd.read_csv(TABLE_DIR / "rul.csv")
    keys = [t["key"] for t in config["eol_thresholds"]]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{RMSE (Ah)} & "
             r"\multicolumn{2}{c}{EOL at 1.4 Ah} & "
             r"\multicolumn{2}{c}{EOL at 80\% $C_0$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Held-out & exp. & no-fade & obs. & pred. & obs. & pred. \\",
             r"\midrule"]
    for battery in config["batteries"]:
        rm = b[(b.test_battery == battery)].set_index("model")["rmse_Ah"]
        cells = []
        for key in keys:
            r = rul[(rul.threshold == key) & (rul.task == "B_unseen") &
                    (rul.battery_id == battery) & (rul.model == model)].iloc[0]
            obs = (fmt_cycle(r.observed_eol) if not r.censored
                   else f"$>${r.last_measured_cycle}")
            pred = fmt_cycle(r.predicted_eol)
            if pd.notna(r.single_fit_eol_min):
                pred += (f" [{fmt_cycle(r.single_fit_eol_min)}--"
                         f"{fmt_cycle(r.single_fit_eol_max)}]")
            cells += [obs, pred]
        lines.append(f"{battery} & {rm[model]:.3f} & "
                     f"{rm['baseline_no_fade']:.3f} & " + " & ".join(cells)
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(TABLE_DIR / "tab_unseen.tex", lines)


def table_rul_a(config):
    rul = pd.read_csv(TABLE_DIR / "rul.csv")
    a = rul[rul.task == "A_known"]
    names = {t["key"]: ("1.4 Ah" if t["kind"] == "absolute" else "80\\%")
             for t in config["eol_thresholds"]}
    lines = [r"\begin{tabular}{@{}llrr" + "r" * len(MODEL_NAMES) + r"@{}}",
             r"\toprule",
             r"EOL & Cell & now & obs. & "
             + " & ".join(SHORT_NAMES[n] for n in MODEL_NAMES) + r" \\",
             r"\midrule"]
    for key in names:
        for battery in config["batteries"]:
            rows = a[(a.threshold == key) & (a.battery_id == battery)]
            first = rows.iloc[0]
            now = int(first.prediction_cycle)
            if not first.valid:
                obs = "reached"
                preds = ["--"] * len(MODEL_NAMES)
            else:
                obs = (fmt_cycle(first.observed_rul) if not first.censored
                       else f"$>${first.last_measured_cycle - now}")
                preds = [fmt_cycle(rows[rows.model == m].predicted_rul.iloc[0])
                         for m in MODEL_NAMES]
            lines.append(f"{names[key]} & {battery} & {now} & {obs} & "
                         + " & ".join(preds) + r" \\")
        lines.append(r"\midrule" if key != list(names)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    write(TABLE_DIR / "tab_rul_a.tex", lines)


def main():
    args = parse_args(__doc__)
    config = load_config(args.config)
    ensure_output_dirs()
    table_batteries(config)
    table_models(config)
    table_unseen(config)
    table_rul_a(config)


if __name__ == "__main__":
    main()
