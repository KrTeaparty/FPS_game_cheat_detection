import json, os, numpy as np
from scipy.stats import mannwhitneyu
V=os.path.expandvars(r"$EXP_ROOT/rev3_clean_rerun_and_control")
B=os.path.expandvars(r"$EXP_ROOT")
U=json.load(open(f"{V}/results_p/unit_eval_p.json",encoding="utf-8"))["heads"]
cm=json.load(open(f"{B}/continuous_eval_data/results/cheat_metadata_all24.json",encoding="utf-8"))
km=json.load(open(f"{V}/protocol/ctrl_metadata_clean.json",encoding="utf-8"))
spin={(c["match"],int(c["round"])) for c in cm if "Spin" in c["style"]}
cid={(c["match"],int(c["round"])):c["id"] for c in cm}
print("spin rounds",sorted(spin))
for h,d in U.items():
    by={r["id"]:r for r in d["rows"]}
    res={}
    for mm in ("M1","M2"):
        sp,ns,ssp,sns=[],[],[],[]
        for c in km:
            if not c["match"].startswith(mm) or c["id"] not in by: continue
            k=(c["match"],int(c["round"])); r=by[c["id"]]
            (sp if k in spin else ns).append((r["round_score"],c["role"],float((np.array(r["clips"])>0.5).mean())))
        for c in cm:
            if c["match"].startswith(mm):
                (ssp if (c["match"],int(c["round"])) in spin else sns).append(by[c["id"]]["round_score"])
        a=[x[0] for x in sp]; b=[x[0] for x in ns]
        res[mm]=(len(sp),round(np.mean(a),3),len(ns),round(np.mean(b),3),round(np.mean([x[2] for x in sp]),3),round(np.mean([x[2] for x in ns]),3),
                 round(mannwhitneyu(a,b,alternative="greater").pvalue,3),round(np.mean(ssp),3),round(np.mean(sns),3))
    print(h,res)
# per role UR-DMU
d=U["UR_DMU_seg16"];by={r["id"]:r for r in d["rows"]}
for role in ("C1","C2","C3"):
    for mm in ("M1","M2"):
        a=[by[c["id"]]["round_score"] for c in km if c["role"]==role and c["match"].startswith(mm) and (c["match"],int(c["round"])) in spin]
        b=[by[c["id"]]["round_score"] for c in km if c["role"]==role and c["match"].startswith(mm) and (c["match"],int(c["round"])) not in spin]
        print(role,mm,"spin",np.round(a,3),"non",round(np.mean(b),3))
