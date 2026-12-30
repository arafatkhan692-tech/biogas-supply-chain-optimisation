"""Re-optimize dispatch by LP for each installed design and independent draw."""
from functools import lru_cache
from s07_sampling import D, P, I, N, J, solver, samples, root, out, jobs
from baselines import config_A, config_B
import highspy as hs
import numpy as np
import pandas as pd
import json
from s07_sampling import base


@lru_cache(None)
def draws(n,seed,p,res):
    return samples(n,seed,p,res)


def evaluate(fac,sc,floor=0):
    """Return cost in millions, fraction treated and truck tonne-km (millions)."""
    cap = sum(D["ccap"][f] for f in fac)/1e6
    if not fac:
        return np.zeros((len(sc),3)) if not floor else np.full((len(sc),3),np.nan)
    h = solver()
    use = {j:n for j,k,n in fac}
    arcs = [(i,j) for i,j in D["arcs"] if j in use]
    lengths = np.array([D["dist"][i,j] for i,j in arcs])
    load = np.array([0 if i==j else P["load_cost"] for i,j in arcs])
    op = np.array([P["cop"][use[j]] for i,j in arcs])
    beta = np.array([D["beta"][use[j]] for i,j in arcs])
    a = np.arange(len(arcs),dtype=np.int32)
    b = np.arange(len(I),dtype=np.int32)
    h.addVars(len(a),np.zeros(len(a)),np.ones(len(a))*10)
    for i in I:
        ix = [k for k,(ii,j) in enumerate(arcs) if ii==i]
        h.addRow(0,1,len(ix),ix,[1.]*len(ix))
    for j,k,n in fac:
        ix = [l for l,(i,jj) in enumerate(arcs) if jj==j]
        h.addRow(0,P["K_levels"][k]/1e6,len(ix),ix,[1.]*len(ix))
    if floor:
        h.addRow(0,10,len(a),a,np.ones(len(a)))
    result = []
    for z in sc:
        q = np.array([z["Q"][i]/1e6 for i in I])
        h.changeRowsBounds(len(b),b,np.zeros(len(b)),q)
        if floor:
            h.changeRowBounds(len(b)+len(fac),floor*q.sum(),10)
        c = load+op+P["haul_rate"]*z["phi"]*lengths-beta*z["theta"]*z["rho_val"]
        h.changeColsCost(len(a),a,c)
        h.run()
        if h.getModelStatus()==hs.HighsModelStatus.kInfeasible:
            result.append([np.nan]*3)
            continue
        assert h.getModelStatus()==hs.HighsModelStatus.kOptimal
        x = np.asarray(h.getSolution().col_value)
        result.append([cap+x@c,x.sum()/q.sum(),x@lengths])
    return np.array(result)


def stats(c):
    c = np.asarray(c)
    assert len(c)%10==0
    return dict(mean=c.mean(),sd=c.std(),tail=np.sort(c)[-len(c)//10:].mean(),
                loss=(c>0).mean())


@lru_cache(None)
def test(fac,p,res,floor):
    return evaluate(fac,draws(1000,99,p,res),floor)


def candidates(job):
    # Incumbents for the SAME draws, regardless of risk weight, are feasible
    # alternatives. Do not share training draws across replications.
    n,seed,w,p,res,floor = job
    if not floor:
        yield ()
        for key in ["C_opt","C_optCL"]:
            yield tuple(sorted(map(tuple,base[key]["facilities"])))
    for v in ([0,1] if floor else [0,.5,.75,1]):
        key = "_".join(map(str,(n,seed,v,p,res,floor)))
        d = json.loads((out/(key+".json")).read_text())["design"]
        if d is not None:
            yield tuple(sorted(map(tuple,d)))


def score():
    rows = []
    for job in jobs():
        path = out/("_".join(map(str,job))+".json")
        r = json.loads(path.read_text())
        raw = r.pop("design")
        r["raw_sites"] = None if raw is None else " ".join("-".join(i) for i in raw)
        p,res,f = r["shock"],r["resid"],r["floor"]
        train = draws(r["size"],r["seed"],p,res)
        best = np.inf
        for candidate in sorted(set(candidates(job))):
            zz = evaluate(candidate,train,f)
            if not np.isfinite(zz).all():
                continue
            st = stats(zz[:,0])
            obj = (1-r["w"])*st["mean"]+r["w"]*st["tail"]
            if raw is not None and candidate == tuple(sorted(map(tuple,raw))):
                assert abs(obj-r["obj"])<1e-4, (path,obj,r["obj"])
            if obj < best:
                best,design,trainstats,z = obj,candidate,st,zz
        assert np.isfinite(best) and best >= r["bound"]-1e-4, path
        r["best"] = best
        r["absolute_gap"] = max(0,best-r["bound"])
        a = test(design,p,res,f)
        valid = a[np.isfinite(a[:,0])]
        # Never average a design over a selected subset of the test draws.
        if len(valid)==len(a):
            r.update(stats(a[:,0]),treated=a[:,1].mean(),tkm=a[:,2].mean())
        r.update(sites=" ".join("-".join(i) for i in design),plants=len(design),
                 cm=sum(n=="CM" for j,k,n in design),
                 capacity=sum(P["K_levels"][k] for j,k,n in design),
                 train_mean=trainstats["mean"],train_tail=trainstats["tail"],
                 train_treated=z[:,1].mean(),failures=len(a)-len(valid),
                 shocks=sum(s["shock"] for s in train))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(root/"sampling.csv",index=False)
    main = df.query("floor == 0 and shock == .1 and resid == 'm1'").copy()
    for j in J:
        main[j] = main.sites.str.contains(j+"-",regex=False)
    g = main.groupby(["size","w"])
    g[J].mean().to_csv(root/"site_frequency.csv")
    g[["mean","tail","plants","cm","capacity","treated","absolute_gap"]].agg(
        ["mean","min","max","std"]).to_csv(root/"stability.csv")


if __name__=="__main__":
    score()
