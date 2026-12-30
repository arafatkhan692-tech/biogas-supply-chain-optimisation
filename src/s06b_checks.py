"""Alternative historical calibration and policy conventions."""
import pandas as pd
from s06_sensitivity import op, experiment, P, base, config_B, build, calibrate_dispersion, build_model, solve, summary
from instance import farms

rows = []
for label,changes in [
    ("11 nearest",{}),
    ("methane RIN",{"rin_per_mmbtu":.9004/.077}),
    ("illustrative CI -351",{"lcfs_t_per_mmbtu":(87.89*.9+351)*1055.06*.903/1e6}),
    ("CARB cost scale",{"dig_capex_ref":{"CL":12146*(100000/21.097)**.75*313.689/245.120,"CM":7e6},
                         "pipe_capex_per_km":200000/1.609344*313.689/245.120,
                         "interconnect":{"hub":5.5e6*313.689/245.120,"farm":3e6,"town":2e6}})]:
    P.update(base)
    P.update(changes)
    r,l = calibrate_dispersion(farms(op),core=11 if label=="11 nearest" else 12)
    D = build(op,r_disp=r)
    B = config_B(D)
    row = dict(test=label,radius=r,core=l,km=B["pipe_km"],B=B["net"])
    for key in ["C","CL"]:
        if key=="CL":
            D["N"]=["CL"]
        m=build_model(D)
        info=solve(m,gap=.001)
        row[key]=summary(m,D)["net"]
        row[key+"_bound"]=info["bound"]
    rows.append(row)
pd.DataFrame(rows).to_csv("results/tables/alternative_checks.csv",index=False)
