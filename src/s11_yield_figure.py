"""Link the CM/CL regression intervals to the deterministic technology sweep."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

tables = Path("results/tables")
fits = pd.read_csv(tables / "regression_checks.csv")
cm = fits[fits.term.str.endswith("[T.CM]")].set_index(["sample", "model"])
spec = [("all", "M2"), ("filtered", "M2"), ("all", "CA"),
        ("all", "climate"), ("all", "adjusted")]
est, low, high = np.exp(cm.loc[spec, ["coef", "low", "high"]].to_numpy()).T
sweep = json.loads((tables / "det_sweeps.json").read_text())["cm_yield_ratio"]
left = max(row["v"] for row in sweep if row["cm"] == 0)
right = min(row["v"] for row in sweep if row["cm"] > 0)
fig, ax = plt.subplots(figsize=(3.55, 1.53), layout="constrained")
ax.axvspan(left, right, color="#f2c470", alpha=.68, linewidth=0)
ax.axvline(1, color="#444444", linestyle="--", lw=.85)
y = np.arange(len(spec))[::-1]
ax.errorbar(est, y, xerr=[est-low,high-est], fmt="o", color="#165675",
            markersize=4, capsize=2.5, lw=1.15)
ax.set_yticks(y, ["M2", "M2 filtered", "M2 + CA", "+ HDD", "+ start year"])
ax.set_xticks([.8,1,1.5,2,2.5])
ax.set(xlim=(.68,2.82), ylim=(-.50,4.50))
ax.set_xlabel("CM/CL output ratio (95% confidence interval)",fontsize=7.5,labelpad=1)
ax.spines[["left","top","right"]].set_visible(False)
ax.tick_params(axis="both",labelsize=7.5,length=2,pad=2)
ax.tick_params(axis="y",length=0)
fig.savefig("results/figures/fig_yield_ratio.pdf")
