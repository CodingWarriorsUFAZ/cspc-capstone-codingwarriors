"""Step 7 - Copy the generated figures and LaTeX tables into paper/.

The paper/ folder is then self-contained and can be uploaded to Overleaf
as it is (Overleaf cannot see the results/ folder).
"""

import shutil
from pathlib import Path

from scripts.common import FIG_DIR, TABLE_DIR, parse_args

PAPER = Path("paper")


def main():
    parse_args(__doc__)
    for src_dir, pattern, dest in [(FIG_DIR, "*.png", PAPER / "figures"),
                                   (TABLE_DIR, "tab_*.tex", PAPER / "tables")]:
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(src_dir.glob(pattern)):
            shutil.copy2(f, dest / f.name)
            print(f"copied {f} -> {dest / f.name}")


if __name__ == "__main__":
    main()
