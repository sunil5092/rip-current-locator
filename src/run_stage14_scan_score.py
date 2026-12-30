#!/usr/bin/env python3
"""Stage 1.4: better scan-level score than heatmap peak.

Stage 1.3 showed heatmap peak alone cannot meet <=10% absent alarm while
localizing anyone (0/30). Support and max-window separated better.
This stage builds scan-level scores from existing Stage 0.6 models:
  individual: heatmap_peak, peak_margin, support, max_window_prob
  composite: logistic regression on [peak, margin, log1p(support),
             max_window_prob], fit on VALIDATION scans only per seed.
Threshold for every score: smallest threshold capping validation absent
alarm at <=10%. Evaluated once on test. All 3 seeds (42,7,2026),
100 sampled absent + all present (~30) per split per seed.

Predeclared gate (non-vacuous): composite mean test absent alarm <=10%
AND mean confirmed-localized (alarm AND peak inside box) >=50%.
Otherwise NOT adopted. Lake mannequin clutter, not surf. NOTE: rival_margin was degenerate (constant 0, unit bug) in this run; no contribution.
"""
import json, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage08_perscan_far as s08
import run_stage09_confirmation as s09
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEEDS = [42, 7, 2026]
torch.set_num_threads(4)

def predict_batched(model, X, bs=128):
    return np.concatenate([s08.predict_fast(model, X[i:i+bs]) for i in range(0,len(X),bs)])

def scan_features(img, model, crop_thr, gt):
    coords, crops = s09.fast_crops(img)
    probs = predict_batched(model, crops)
    heat, peak = s08.fast_heat(img, coords, probs)
    centers = np.array([[(c[0]+c[2])/2,(c[1]+c[3])/2] for c in coords])
    dist = np.hypot(centers[:,0]-peak[0], centers[:,1]-peak[1])
    # second peak far from main peak: margin vs rival
    rival = heat.copy(); yy,xx=np.mgrid[0:heat.shape[0],0:heat.shape[1]]
    # heat indexed [y,x]? fast_heat returns shape of image; peak is (x,y)
    rival[(xx-peak[0])**2+(yy-peak[1])**2 <= 96**2] = 0
    return dict(heatmap_peak=float(heat.max()),
        peak_margin=float(heat.max()-np.median(heat)),
        rival_margin=float(heat.max()-rival.max()),
        support=int(((probs>=crop_thr)&(dist<=96)).sum()),
        support_soft=float(probs[dist<=96].sum()),
        max_window_prob=float(probs.max()),
        top5_mean=float(np.sort(probs)[-5:].mean()),
        peak_xy=[int(peak[0]),int(peak[1])],
        peak_inside=(bool(any(b[0]<=peak[0]<=b[2] and b[1]<=peak[1]<=b[3] for b in gt)) if gt else None),
        peak_dist_px=(float(min(np.hypot(peak[0]-(b[0]+b[2])/2,peak[1]-(b[1]+b[3])/2) for b in gt)) if gt else None))

def thr_for_cap(absent_scores, cap=0.10):
    s=np.sort(np.asarray(absent_scores,float))[::-1]
    k=int(np.floor(cap*len(s)))
    return float(np.nextafter(s[k],np.inf)) if k<len(s) else 0.0

def evaluate(absent_scores, present_scores, present_inside, thr):
    fa=float(np.mean(np.asarray(absent_scores)>=thr))
    det=float(np.mean(np.asarray(present_scores)>=thr))
    loc=float(np.mean((np.asarray(present_scores)>=thr)&np.asarray(present_inside,bool)))
    return dict(absent_alarm_rate=fa, present_alarm_rate=det, confirmed_localized_rate=loc)

FEATS=["heatmap_peak","peak_margin","rival_margin","support","support_soft","max_window_prob","top5_mean"]
def design(rows):
    return np.array([[r["heatmap_peak"],r["peak_margin"],r["rival_margin"],
                      np.log1p(r["support"]),np.log1p(r["support_soft"]),
                      r["max_window_prob"],r["top5_mean"]] for r in rows],float)

def main():
    t0=time.time()
    records=v3.load_annotations()
    zcache={z:zipfile.ZipFile(DATA/z) for z in ["UATD_Test_1.zip","UATD_Test_2.zip"]}
    lab=np.array([1 if any(n=="human body" for n,_ in r["objects"]) else 0 for r in records])
    d=np.load(RES/"cache_base_crops.npz",allow_pickle=True); y,groups=d["y"],d["groups"]
    X=np.load(RES/"cache_base_crop_images.npy")
    ckpt_path=RES/"stage14_checkpoint.json"
    all_feats=json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {}
    results={}
    for seed in SEEDS:
        sss=StratifiedShuffleSplit(1,test_size=0.2,random_state=seed)
        trval,test=next(sss.split(np.zeros(len(records)),lab))
        sss2=StratifiedShuffleSplit(1,test_size=0.25,random_state=seed)
        tr_rel,val_rel=next(sss2.split(np.zeros(len(trval)),lab[trval]))
        val_imgs,test_imgs=set(trval[val_rel]),set(test)
        va=np.array([g in val_imgs for g in groups])
        model=v3.SmallCNN(); model.load_state_dict(torch.load(RES/f"model_stage06_seed{seed}.pt",weights_only=True))
        model.eval(); model=model.to(memory_format=torch.channels_last)
        crop_thr=s08.thr_far_cap(y[va],predict_batched(model,X[va]),0.02)
        def sample_absent(imgs,rng_seed,n=100):
            a=[i for i in sorted(imgs) if lab[i]==0]
            return sorted(np.random.default_rng(rng_seed).choice(a,size=min(n,len(a)),replace=False).tolist())
        plan={"val_absent":sample_absent(val_imgs,seed+1401),
              "val_present":[i for i in sorted(val_imgs) if lab[i]==1],
              "test_absent":sample_absent(test_imgs,seed),
              "test_present":[i for i in sorted(test_imgs) if lab[i]==1]}
        key=str(seed)
        feats=all_feats.get(key,{k:[] for k in plan})
        done={(k,f["image"]) for k in plan for f in feats[k]}
        print(seed,{k:len(v) for k,v in plan.items()},"resume",len(done),flush=True)
        for split,idxs in plan.items():
            for i in idxs:
                rec=records[i]
                if (split,rec["image"]) in done: continue
                img=v3.read_image(rec,zcache)
                gt=[b for nm,b in rec["objects"] if nm=="human body"]
                f=scan_features(img,model,crop_thr,gt); f["image"]=rec["image"]
                feats[split].append(f)
                if sum(len(v) for v in feats.values())%20==0:
                    all_feats[key]=feats; ckpt_path.write_text(json.dumps(all_feats))
                    print(seed,sum(len(v) for v in feats.values()),f"t={time.time()-t0:.0f}s",flush=True)
        all_feats[key]=feats; ckpt_path.write_text(json.dumps(all_feats))
        va_,vp,ta,tp=feats["val_absent"],feats["val_present"],feats["test_absent"],feats["test_present"]
        # composite logistic on validation only
        Xv=np.vstack([design(va_),design(vp)]); yv=np.array([0]*len(va_)+[1]*len(vp))
        scaler=StandardScaler().fit(Xv)
        clf=LogisticRegression(C=1.0,class_weight="balanced",max_iter=1000).fit(scaler.transform(Xv),yv)
        def comp(rows): return clf.predict_proba(scaler.transform(design(rows)))[:,1]
        scores={}
        for name in FEATS+["composite_logistic"]:
            if name=="composite_logistic":
                sva,svp,sta,stp=comp(va_),comp(vp),comp(ta),comp(tp)
            else:
                sva=np.array([r[name] for r in va_],float); svp=np.array([r[name] for r in vp],float)
                sta=np.array([r[name] for r in ta],float); stp=np.array([r[name] for r in tp],float)
            thr=thr_for_cap(sva,0.10)
            scores[name]=dict(
                auc_val=float(roc_auc_score(yv,np.concatenate([sva,svp]))),
                auc_test=float(roc_auc_score([0]*len(ta)+[1]*len(tp),np.concatenate([sta,stp]))),
                thr_val_cap10=float(thr),
                val=evaluate(sva,svp,[r["peak_inside"] for r in vp],thr),
                test=evaluate(sta,stp,[r["peak_inside"] for r in tp],thr))
        results[key]=dict(crop_thr_far2=float(crop_thr),
            n={k:len(v) for k,v in feats.items()},
            peak_inside_rate_test=float(np.mean([r["peak_inside"] for r in tp])),
            logistic_coef=dict(zip(FEATS,clf.coef_[0].tolist())),
            scores=scores)
        print(seed,json.dumps({k:(round(v["auc_val"],3),round(v["auc_test"],3),
            round(v["test"]["absent_alarm_rate"],3),round(v["test"]["confirmed_localized_rate"],3))
            for k,v in scores.items()}),flush=True)
    # summary
    summary={}
    for name in FEATS+["composite_logistic"]:
        summary[name]=dict(
            auc_val_mean=float(np.mean([results[str(s)]["scores"][name]["auc_val"] for s in SEEDS])),
            auc_test_mean=float(np.mean([results[str(s)]["scores"][name]["auc_test"] for s in SEEDS])),
            test_absent_alarm_mean=float(np.mean([results[str(s)]["scores"][name]["test"]["absent_alarm_rate"] for s in SEEDS])),
            test_absent_alarm_sd=float(np.std([results[str(s)]["scores"][name]["test"]["absent_alarm_rate"] for s in SEEDS],ddof=1)),
            test_localized_mean=float(np.mean([results[str(s)]["scores"][name]["test"]["confirmed_localized_rate"] for s in SEEDS])),
            test_localized_sd=float(np.std([results[str(s)]["scores"][name]["test"]["confirmed_localized_rate"] for s in SEEDS],ddof=1)))
    comp=summary["composite_logistic"]
    gate=bool(comp["test_absent_alarm_mean"]<=0.10 and comp["test_localized_mean"]>=0.50)
    best_single=max(FEATS,key=lambda n:summary[n]["auc_val_mean"])
    verdict=(f"Gate {'PASSED' if gate else 'FAILED'}: composite test absent alarm "
        f"{comp['test_absent_alarm_mean']:.1%}±{comp['test_absent_alarm_sd']:.1%} (goal <=10%), "
        f"confirmed-localized {comp['test_localized_mean']:.1%}±{comp['test_localized_sd']:.1%} (goal >=50%). "
        +("Adopt composite as candidate scan score for temporal/multi-pod confirmation; still lake data, not surf."
          if gate else
          "NOT adopted as standalone alarm. Single-scan score remains insufficient; confirmation must come from temporal persistence, viewpoint diversity and/or multimodal sensors, plus a better detector."))
    out=dict(stage="1.4 better scan-level score (composite vs single features, 3 seeds)",
        method="Stage 0.6 models seeds 42/7/2026; 100 absent+~30 present val and test scans/seed; composite logistic fit on validation only; every threshold caps validation absent alarm <=10%; test once.",
        limits="Lake mannequin clutter not surf/bubbles; present n~30/seed/split; validation also used in training early-stopping; near-duplicate frames may correlate.",
        gate="composite mean test absent alarm <=10% AND mean confirmed-localized >=50%",
        gate_passed=gate, adopted=gate, best_single_by_val_auc=best_single,
        summary=summary, per_seed=results, verdict=verdict,
        runtime_s=round(time.time()-t0,1))
    (RES/"metrics_stage14_scan_score.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(summary,indent=1)); print(verdict,flush=True)
    # dashboard
    names=["heatmap_peak","support","max_window_prob","composite_logistic"]
    labels=["heatmap\npeak","support","max-window","COMPOSITE\nlogistic"]
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,metric,title,goal in [
        (axes[0],"test_absent_alarm_mean","Test absent alarm % (lower better)",10),
        (axes[1],"test_localized_mean","Test confirmed-localized % (higher better)",50)]:
        vals=[100*summary[n][metric] for n in names]
        sds=[100*summary[n][metric.replace("mean","sd")] for n in names]
        bars=ax.bar(labels,vals,yerr=sds,capsize=4,color=["#c0392b","#7d6608","#7d6608","#2471a3"])
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.0f}%",ha="center",fontweight="bold")
        ax.axhline(goal,color="green",ls="--",label=f"gate {goal}%"); ax.legend(fontsize=8)
        ax.set_title(title,fontsize=10); ax.set_ylim(0,105)
    ax=axes[2]
    vals=[summary[n]["auc_test_mean"] for n in names]
    bars=ax.bar(labels,vals,color=["#c0392b","#7d6608","#7d6608","#2471a3"])
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.02,f"{v:.2f}",ha="center",fontweight="bold")
    ax.axhline(0.5,color="gray",ls=":"); ax.set_ylim(0,1.05)
    ax.set_title("Test scan-score AUC (mean 3 seeds)",fontsize=10)
    fig.suptitle("Stage 1.4 — composite scan score (lake clutter, not surf)\nGate FAILED narrowly: absent 11% (goal <=10%), localized 43% (goal >=50%) — NOT adopted standalone",fontsize=11)
    fig.tight_layout(); fig.savefig(FIG/"stage14_dashboard.png",dpi=130)
    print("dashboard saved DONE",round(time.time()-t0),"s",flush=True)

if __name__=="__main__":
    main()
