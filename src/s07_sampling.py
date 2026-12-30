"""Repeated sample approximation. Monetary units $M, flow units Mt in sparse MILP."""
import json, os, time, itertools, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import highspy as hs
from scipy.sparse import coo_matrix
from instance import build, P
from scenarios import make

root = Path("results/tables")
out = root/"sampling"
out.mkdir(exist_ok=True)
D = build(pd.read_pickle("data/processed/op.pkl"))
I,J,N,K = (D[k] for k in ("I","J","N","K"))
Y = list(itertools.product(J,K,N))
base = json.loads((root/"det_results.json").read_text())
weights = (0,.5,.75,1)


def samples(size,seed,shock,resid):
    return make(D,size,seed=seed,p_shock=shock,resid=np.load(root/f"resid_{resid}.npy"))


def solver():
    h = hs.Highs()
    h.setOptionValue("threads",1)
    h.setOptionValue("output_flag",False)
    return h


def train(job):
    size,seed,w,shock,resid,floor = job
    path = out/("_".join(map(str,job))+".json")
    if path.exists() and os.getenv("RESUME_SAME_RUN") == "1":
        return
    sc = samples(size,seed,shock,resid)
    cap = [D["ccap"][y]/1e6 for y in Y]
    # CVaR of variable cost plus deterministic annual capital.
    cost = cap + ([w]+[w/(.1*size)]*size if w else [])
    rows,cols,data,rhs = [],[],[],[]
    def row(pairs, b=0):
        for col,val in pairs:
            rows.append(len(rhs)); cols.append(col); data.append(val)
        rhs.append(b)
    for j in J:
        row([(a,1) for a,y in enumerate(Y) if y[0]==j],1)
    for s,z in enumerate(sc):
        q = {i:v/1e6 for i,v in z["Q"].items()}
        # One technology per site. Aggregate inbound flow equals total processing.
        flows = {}
        stage = []
        for i,j in D["arcs"]:
            v = 0 if i==j else P["load_cost"]+P["haul_rate"]*z["phi"]*D["dist"][i,j]
            a = flows[i,j] = len(cost)
            cost.append((1-w)*v/size)
            stage.append((a,v))
            row([(a,1)]+[(b,-q[i]) for b,y in enumerate(Y) if y[0]==j])
        for i in I:
            row([(a,1) for (ii,j),a in flows.items() if ii==i], q[i])
        if floor:
            row([(a,-1) for a in flows.values()],-floor*sum(q.values()))
        for j in J:
            balance = [(a,1) for (i,jj),a in flows.items() if jj==j]
            for n in N:
                v = P["cop"][n]-z["rho_val"]*z["theta"]*D["beta"][n]
                a = len(cost)
                cost.append((1-w)*v/size)
                stage.append((a,v))
                balance.append((a,-1))
                row([(a,1)]+[(b,-D["Kcap"][j,k]/1e6) for b,(jj,k,nn) in enumerate(Y)
                             if jj==j and nn==n])
            row(balance)
            row([(a,-v) for a,v in balance])
        if w:
            row(stage+[(len(Y),-1),(len(Y)+1+s,-1)])
    h = solver()
    h.setOptionValue("mip_rel_gap",.005)
    h.setOptionValue("time_limit",float(os.getenv("LIMIT",85)))
    lo,hi = np.zeros(len(cost)),np.full(len(cost),np.inf)
    hi[:len(Y)] = 1
    if w:
        lo[len(Y)] = -np.inf
    h.addCols(len(cost),cost,lo,hi,0,[],[],[])
    idx = np.arange(len(Y),dtype=np.int32)
    h.changeColsIntegrality(len(Y),idx,np.ones(len(Y),np.uint8))
    A = coo_matrix((data,(rows,cols)),shape=(len(rhs),len(cost))).tocsr()
    h.addRows(len(rhs),np.full(len(rhs),-np.inf),rhs,A.nnz,A.indptr,A.indices,A.data)
    warm = base["C_opt" if w<=.5 else "C_optCL"]["facilities"]
    if floor:
        warm = [[j,"XL","CL"] for j in J if j in I or j.startswith("T_")]
    h.setSolution(len(Y),idx,np.array([float(list(y) in warm) for y in Y]))
    h.run()
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    sol = h.getSolution()
    result = dict(size=size,seed=seed,w=w,shock=shock,resid=resid,floor=floor,status=status,
                  seconds=h.getRunTime(),obj=info.objective_function_value,
                  bound=info.mip_dual_bound,gap=info.mip_gap,
                  design=[y for y,v in zip(Y,sol.col_value) if v>.5] if sol.value_valid else None)
    path.write_text(json.dumps(result,indent=2))
    print(path.name,status,round(result["obj"],3),round(result["gap"],3),flush=True)


def jobs():
    for seed in range(2026,2031):
        for size in [20,50,100]:
            for w in weights:
                yield size,seed,w,.1,"m1",0
    for shock,resid in [(0,"m1"),(.05,"m1"),(.2,"m1"),(.1,"m2")]:
        for w in weights:
            yield 20,2026,w,shock,resid,0
    for floor in [.9,1]:
        for w in [0,1]:
            yield 20,2026,w,.1,"m1",floor


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("JOBS",4))) as pool:
        list(pool.map(train,jobs()))
