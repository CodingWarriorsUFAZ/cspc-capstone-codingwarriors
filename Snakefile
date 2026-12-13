# Snakemake pipeline: raw data -> every table and figure used in the paper.
#
# Run everything (from the repository root, inside the conda environment):
#     snakemake --cores 1
# Snakemake only re-runs a step when its inputs or code changed.
# See the full plan without running anything:
#     snakemake -n

configfile: "config.yaml"

RAW = config["raw_data"]
SRC = ["src/data.py", "src/models.py", "src/metrics.py",
       "src/validation.py", "src/rul.py", "src/plotting.py",
       "scripts/common.py", "config.yaml"]
FIG = "results/figures"
TAB = "results/tables"


FIGURES = ["fig1_capacity", "fig2_fits", "fig3_task_a", "fig4_task_b"]
TABLES = ["tab_batteries", "tab_models", "tab_unseen", "tab_rul_a"]


rule all:
    input:
        expand("paper/figures/{f}.png", f=FIGURES),
        expand("paper/tables/{t}.tex", t=TABLES),


rule eda:
    input: RAW, SRC, "scripts/run_eda.py"
    output:
        f"{TAB}/data_quality.csv",
        f"{TAB}/battery_summary.csv",
        f"{FIG}/fig1_capacity.png",
    shell: "python -m scripts.run_eda --config config.yaml"


rule fit_all_data:
    input: RAW, SRC, "scripts/run_fitting.py"
    output:
        f"{TAB}/fit_all_data.csv",
        f"{TAB}/residuals.csv",
        f"{FIG}/fig2_fits.png",
    shell: "python -m scripts.run_fitting --config config.yaml"


rule task_a_known_battery:
    input: RAW, SRC, "scripts/run_task_a.py"
    output:
        f"{TAB}/task_a_metrics.csv",
        f"{TAB}/task_a_predictions.csv",
        f"{FIG}/fig3_task_a.png",
    shell: "python -m scripts.run_task_a --config config.yaml"


rule task_b_unseen_battery:
    input: RAW, SRC, "scripts/run_task_b.py"
    output:
        f"{TAB}/task_b_metrics.csv",
        f"{TAB}/task_b_predictions.csv",
        f"{FIG}/fig4_task_b.png",
    shell: "python -m scripts.run_task_b --config config.yaml"


rule rul:
    input: RAW, SRC, "scripts/run_rul.py"
    output: f"{TAB}/rul.csv"
    shell: "python -m scripts.run_rul --config config.yaml"


rule latex_tables:
    input:
        "scripts/make_tables.py",
        f"{TAB}/battery_summary.csv",
        f"{TAB}/fit_all_data.csv",
        f"{TAB}/task_a_metrics.csv",
        f"{TAB}/task_b_metrics.csv",
        f"{TAB}/rul.csv",
    output:
        f"{TAB}/tab_batteries.tex",
        f"{TAB}/tab_models.tex",
        f"{TAB}/tab_unseen.tex",
        f"{TAB}/tab_rul_a.tex",
    shell: "python -m scripts.make_tables --config config.yaml"


rule paper_assets:
    # Copy figures and tables into paper/ so it can be uploaded to Overleaf.
    input:
        "scripts/copy_paper_assets.py",
        expand(f"{FIG}/{{f}}.png", f=FIGURES),
        expand(f"{TAB}/{{t}}.tex", t=TABLES),
    output:
        expand("paper/figures/{f}.png", f=FIGURES),
        expand("paper/tables/{t}.tex", t=TABLES),
    shell: "python -m scripts.copy_paper_assets"
