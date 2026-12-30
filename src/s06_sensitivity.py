"""Paired layout, collection, cost and minimum-service experiments."""
import copy
import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from instance import P, build, calibrate_dispersion, crf
from baselines import config_A, config_B
from model import build_model, solve, summary

op = pd.read_pickle("data/processed/op.pkl")
base = copy.deepcopy(P)


def experiment(job):
    parameter, value, floor = job
    P.update(copy.deepcopy(base))
    seed = value if parameter == "layout" else 11
    if parameter == "opex":
        P["cop"] = {k: v * value for k, v in P["cop"].items()}
    elif parameter in P:
        P[parameter] = value
    D = build(op, seed=seed)
    # Fixed gas per tonne of captured manure, including when f changes.
    D["beta"] = {k: v * P["recoverable"]/base["recoverable"] for k,v in D["beta"].items()}
    A, B = config_A(D), config_B(D)
    km = value if parameter == "pipe_length" else B["pipe_km"]
    B["net"] += (km-B["pipe_km"])*crf()*P["pipe_capex_per_km"]
    q = sum(D["Q"].values())
    row = dict(parameter=parameter, value=value, floor=floor, supply=q,
               radius=D["r_disp"], core_km=calibrate_dispersion(D["farms"],seed=seed)[1],
               pipe_km=km, A=A["net"], B=B["net"], gas_AB=A["biogas"])
    for name, tech in [("C",["CL","CM"]), ("CL",["CL"])]:
        D["N"] = tech
        model = build_model(D, floor=floor)
        info = solve(model, gap=.001)
        r = summary(model,D)
        assert r["share"] >= floor-1e-6
        row[name] = r["net"]
        row.update({name+"_"+k:r[k] for k in
                    ("biogas","share","n_fac","mean_haul_km","truck_em","treated")})
        row[name+"_foregone"] = (q-r["treated"])*P["em_t_per_head"]/21.097
        row[name+"_sites"] = " ".join("-".join(f) for f in r["facilities"])
        row[name+"_cm"] = r["tech_share"].get("CM",0)
        row[name+"_bound"] = info["bound"]
        row[name+"_status"] = info["status"]
    print(parameter, value, floor, row["C"], flush=True)
    return row


if __name__ == "__main__":
    tests = dict(layout=range(1,31), recoverable=[.70,.85,1.0],
                 opex=[.7,1.3], pipe_length=[35.4,100,200],
                 pipe_capex_per_km=[125000,500000], blower_capex=[150000,450000],
                 lcfs_t_per_mmbtu=[.25,.5], load_cost=[1.25,3.75])
    jobs = [(k,v,0) for k,values in tests.items() for v in values]
    jobs += [(k,v,f) for k,v in [('haul_rate',.25),('haul_rate',1),('lcfs_price',0)]
             for f in [0,.9,1]]
    with ProcessPoolExecutor(int(os.getenv("JOBS",4))) as pool:
        pd.DataFrame(pool.map(experiment, jobs)).to_csv("results/tables/sensitivity.csv",index=False)
