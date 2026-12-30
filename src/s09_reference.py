"""Rebuild reference table and figure inputs with common 1,000-draw test."""
from s08_evaluate import root, out, draws, stats, evaluate, config_A, config_B, D, np, pd, json
r = json.loads((root/"stoch_ckpt.json").read_text())
train,test = (draws(n,seed,.1,"m1") for n,seed in [(20,2026),(1000,99)])
ev,rp = "EV", "RP"
designs = {ev:r["y_EV"],rp:r["y_RPsolver"]}
result = {}
for w in (.5,.75,1):
    item = json.loads((out/f"20_2026_{w}_0.1_m1_0.json").read_text())
    designs[f"w={w}"] = item["design"]
for name,fac in designs.items():
    z = [evaluate(list(map(tuple,fac)),s) for s in (train,test)]
    result[name] = (z[0][:,0],z[1][:,0],z[1][:,1].mean())
for name,func in [("A",config_A),("B",config_B)]:
    result[name] = (*[np.array([func(D,s)["net"]/1e6 for s in sample]) for sample in (train,test)],1.)
rows = []
for name,(ins,oos,treated) in result.items():
    row = dict(design=name,**stats(oos),treated=treated)
    row.update({"in_"+k:v for k,v in stats(ins).items()})
    rows.append(row)
pd.DataFrame(rows).to_csv(root/"reference.csv",index=False)
pd.DataFrame({n:v[1] for n,v in result.items()}).to_csv(root/"reference_draws.csv",index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(r.get("rp_info"),r["WS"],designs)
