"""Generate the numerical LaTeX tables in the supplement."""
from pathlib import Path
import pandas as pd
import sys

root = Path("results/tables")
d = pd.read_csv(root/"regression_checks.csv")
models = [d[(d.model==m)&(d["sample"]==s)].reset_index(drop=True)
          for m in ["M1","M2"] for s in ["all","filtered"]]
labels = ["Intercept","CM","Other digester","Plug flow","Swine","Log herd","Co-digestion"]
with (root/"coefficients.tex").open("w") as f:
    for term,label in zip(models[2].term,labels,strict=True):
        cells = []
        for df in models:
            r = df[df.term==term]
            cells.append("" if r.empty else f"${r.coef.iloc[0]:.3f}$ ({r.se.iloc[0]:.3f})")
        print(label+" & "+" & ".join(cells)+r"\\",file=f)
if "--reg-only" in sys.argv:
    sys.exit(0)

s = pd.read_csv(root/"sampling.csv")
main = s.query("shock == .1 and resid == 'm1' and floor == 0")
assert len(main)==60 and len(s)==80
def span(z):
    return f"${z.min():.2f}$ to ${z.max():.2f}$"
def counts(z):
    return str(z.min()) if z.min()==z.max() else f"{z.min()}--{z.max()}"
with (root/"replicates.tex").open("w") as f:
    for (n,w),g in main.groupby(["size","w"]):
        print(f"{n} & {w:g} & {span(g['mean'])} & {span(g['tail'])} & {counts(g.plants)} & {counts(g.cm)} & {g.absolute_gap.max():.2f} "+r"\\",file=f)
with (root/"policy.tex").open("w") as f:
    for _,r in s.query("size==20 and seed==2026 and floor==0").sort_values(["resid","shock","w"]).iterrows():
        print(f"{r.resid.upper()} & {100*r.shock:.0f} & {r.shocks} & {r.w:g} & {r.plants} & {r.cm} & ${r['mean']:.2f}$ & ${r['tail']:.2f}$ & {100*r.treated:.1f}"+r"\\",file=f)
