#!/usr/bin/env python
"""Build docs/RESULTS.md from results/tables/*.md and results/figures/*.png.

Run after the experiments. It refuses to run when there are no tables.

  python tools/publish_results.py
"""
import shutil
import sys
from datetime import date
from pathlib import Path

TABLES, FIGS = Path("results/tables"), Path("results/figures")
OUT, ASSETS = Path("docs/RESULTS.md"), Path("docs/assets/figures")

SECTIONS = [
    ("RQ1: Router comparison", "compare_"),
    ("RQ2: Distillation and label scarcity", "distill"),
    ("RQ3: Summary vs full history", "summary_"),
    ("RQ4a: Calibration", "calibration_"),
    ("RQ4b: Confidence-based cascade", "cascade_"),
]


def main():
    tables = sorted(p for p in TABLES.glob("*.md")) if TABLES.exists() else []
    if not tables:
        sys.exit("No tables in results/tables. Run the technique run.sh scripts (02-09) first.")
    ASSETS.mkdir(parents=True, exist_ok=True)
    figs = sorted(FIGS.glob("*.png")) if FIGS.exists() else []
    for f in figs:
        shutil.copy(f, ASSETS / f.name)

    lines = [
        "# Results", "",
        f"*Generated {date.today().isoformat()} by `tools/publish_results.py` from `results/tables`. "
        "Definitions of all columns and tests: [Methodology](METHODOLOGY.md).*", "",
        "!!! note \"Reading guide\"",
        "    Accuracy intervals are bootstrap 95% intervals; `p_holm` is the Holm-adjusted McNemar p-value against the reference router. "
        "Cost is a token-price proxy; memory measures are described in the dissertation text.", "",
    ]
    used = set()
    for title, prefix in SECTIONS:
        group = [t for t in tables if t.name.startswith(prefix) and t not in used]
        if not group:
            continue
        lines += [f"## {title}", ""]
        for t in group:
            used.add(t)
            lines += [f"### `{t.stem}`", "", t.read_text().strip(), ""]
        key = prefix.rstrip("_")
        for f in figs:
            if f.name.startswith({"calibration": "reliability", "cascade": "cascade", "distill": "distill_curve"}.get(key, "\0")):
                lines += [f"![{f.stem}](assets/figures/{f.name})", ""]
    rest = [t for t in tables if t not in used]
    if rest:
        lines += ["## Other tables", ""]
        for t in rest:
            lines += [f"### `{t.stem}`", "", t.read_text().strip(), ""]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} from {len(tables)} tables and {len(figs)} figures")


if __name__ == "__main__":
    main()
