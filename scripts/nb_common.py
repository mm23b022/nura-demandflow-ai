"""Helpers to write notebooks from Python cell lists (used by scripts/build_notebooks.py)."""
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

SETUP = '''# --- Setup: make the project importable whether this notebook is opened from the
# --- project root or from the notebooks/ folder.
import os, sys, warnings
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                      # all paths below are relative to the project root
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)                  # fixed seed -> same results every run
pd.set_option("display.width", 160, "display.max_columns", 40)
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 110
print("Project root:", ROOT)'''


def build(cells, path):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (nura)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(new_markdown_cell(src) if kind == "md" else new_code_cell(src))
    nbformat.write(nb, path)
