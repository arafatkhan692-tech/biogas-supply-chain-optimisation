"""Plot reference investment choices with cost-minimizing recourse."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("results/tables/reference.csv").set_index("design")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2,2.7),layout="constrained")
plt.rcParams.update({"font.size":8})
order = ["A","B","EV","RP","w=0.5","w=0.75","w=1"]
for a in (ax,bx):
    a.spines[["top","right"]].set_visible(False)
    a.tick_params(labelsize=8)
    a.axhline(0, color="#999999", lw=.7)
ax.set_xticks(range(len(order)),["A","B","EV","RP","0.5","0.75","1"])
ax.set_xlabel("Benchmark or risk weight",fontsize=8)
for col,label,marker,color in [("in_tail","Training (20)","s","#ae6421"),
                               ("tail","Test (1,000)","o","#135979")]:
    ax.scatter(range(7),d.loc[order,col],s=20,marker=marker,color=color,label=label)
ax.set_ylim(-3, max(d.in_tail.max(),d["tail"].max())+2)
ax.legend(frameon=False,fontsize=7,loc="upper right")
ax.set_ylabel("Worst-decile net cost (US$M/yr)".replace("$",r"\$"),fontsize=8)
ax.set_title("(a) Tail cost by design",fontsize=9)
# Exclude the paired policy, residual and treatment-floor experiments.
runs = pd.read_csv("results/tables/sampling.csv").query(
    "shock == 0.10 and resid == 'm1' and floor == 0"
)
assert len(runs) == 60 and runs.failures.eq(0).all()
assert not runs.duplicated(["size", "seed", "w"]).any()
summary = runs.groupby(["w", "size"])["tail"].agg(["mean", "min", "max", "count"])
sizes = [20, 50, 100]
styles = [(0, "o", "#135979"), (.5, "s", "#ae6421"),
          (.75, "^", "#15745f"), (1, "D", "#823b69")]
for i, (w, marker, color) in enumerate(styles):
    group = summary.loc[w].loc[sizes]
    assert group["count"].eq(5).all()
    y = group["mean"]
    # Offset markers so identical outcomes remain visible.
    x = [k + (i - 1.5)*.073 for k in range(3)]
    bx.errorbar(x, y, yerr=[y-group["min"], group["max"]-y],
                fmt=marker+("--" if w == .5 else "-"), color=color, markersize=4, lw=1.1,
                capsize=2.3, label=f"$w={w:g}$")
bx.set_xticks(range(3), sizes)
bx.set_xlim(-.34, 2.34)
bx.set_ylim(-1.25, 3.95)
bx.set_yticks([-1, 0, 1, 2, 3])
bx.set_xlabel("Training scenarios", fontsize=8)
bx.set_ylabel(r"Test CVaR$_{0.9}$ (US\$M/yr)", fontsize=8)
bx.set_title("(b) Stability across replications", fontsize=9)
bx.legend(loc="upper center", ncol=4, frameon=False, fontsize=7,
          columnspacing=.8, handlelength=1.2, handletextpad=.3)
fig.savefig("results/figures/fig_stochastic.pdf")
