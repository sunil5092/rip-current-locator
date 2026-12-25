#!/usr/bin/env python3
"""Stage 0.9: confirmation policy tuned on VALIDATION scans only.

Saved Stage 0.6 models. For each seed, scan features are computed for
validation absent (sample) + validation present (all human) and, once,
test absent (sample) + test present (all human). A confirmation rule
(heatmap-peak threshold AND support: #windows >= crop-thr within 96px
of peak AND peak-margin over heatmap median) is grid-searched on
validation only: minimize absent-scan alarm subject to present-scan
confirmed-localization >= 80% if feasible; else maximize
(confirmed-localized - 2*absent-alarm). Evaluated once on test.
Persistence across time cannot be measured on stills; support/margin
are single-scan proxies, labelled as such.
"""
import json, sys, time, zipfile, itertools
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage08_perscan_far as s08
import torch
ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT/"data", ROOT/"figures", ROOT/"results"
SEEDS=[int(x) for x in sys.argv[1].split(",")] if len(sys.argv)>1 else [42,7,2026]; MAX_ABSENT=60
torch.set_num_threads(4)


def fast_crops(img):
    """Vectorized window crops: unfold per scale + bilinear resize +
    per-crop 2/98 percentile normalize (torch equivalent of v3.crop_img;
    PIL vs torch bilinear differ slightly, validated in run log)."""
    import torch.nn.functional as F
    arr=np.asarray(img,dtype=np.float32)
    x=torch.from_numpy(arr)[None,None]
    all_coords=[]; all_crops=[]
    for (w,h) in v3.SCALES:
        patches=x.unfold(2,h,32).unfold(3,w,32)  # 1,1,ny,nx,h,w
        ny,nx=patches.shape[2],patches.shape[3]
        patches=patches.reshape(ny*nx,1,h,w)
        resized=F.interpolate(patches,size=(48,48),mode="bilinear",align_corners=False)
        flat=resized.reshape(len(resized),-1)
        lo=torch.quantile(flat,0.02,dim=1,keepdim=True)
        hi=torch.quantile(flat,0.98,dim=1,keepdim=True)
        norm=torch.clamp((flat-lo)/torch.clamp(hi-lo,min=1e-6),0,1).reshape(-1,48,48)
        all_crops.append(norm.numpy())
        for yy in range(ny):
            for xx in range(nx):
                all_coords.append((xx*32,yy*32,xx*32+w,yy*32+h))
    return all_coords,np.concatenate(all_crops)

def scan_features(img, model, thr, gt_boxes):
    okc,crops=fast_crops(img)
    probs=s08.predict_fast(model,crops)
    heat,peak=s08.fast_heat(img,okc,probs)
    centers=np.array([[(c[0]+c[2])/2,(c[1]+c[3])/2] for c in okc])
    dist=np.hypot(centers[:,0]-peak[0],centers[:,1]-peak[1])
    support=int(((probs>=thr)&(dist<=96)).sum())
    support_far=int(((probs>=thr)&(dist>192)).sum())
    inside=None; dmin=None
    if gt_boxes:
        inside=any(b[0]<=peak[0]<=b[2] and b[1]<=peak[1]<=b[3] for b in gt_boxes)
        dmin=float(min(np.hypot(peak[0]-(b[0]+b[2])/2,peak[1]-(b[1]+b[3])/2) for b in gt_boxes))
    return dict(heatmap_peak=float(heat.max()),heatmap_median=float(np.median(heat)),
        peak_margin=float(heat.max()-np.median(heat)),support=support,
        support_far=support_far,max_window_prob=float(probs.max()),
        raw_over_thr=int((probs>=thr).sum()),peak_xy=[int(peak[0]),int(peak[1])],
        peak_inside=inside,peak_dist_px=dmin)

def confirmed(f,rule):
    return (f["heatmap_peak"]>=rule["peak_thr"] and f["support"]>=rule["support_min"]
            and f["peak_margin"]>=rule["margin_min"])

def eval_rule(absent,present,rule):
    fa=float(np.mean([confirmed(f,rule) for f in absent])) if absent else 0
    det=float(np.mean([confirmed(f,rule) for f in present])) if present else 0
    loc=float(np.mean([confirmed(f,rule) and f["peak_inside"] for f in present])) if present else 0
    peak_in=float(np.mean([f["peak_inside"] for f in present])) if present else 0
    return dict(absent_alarm_rate=fa,false_pins_per_10_scans=10*fa,
        present_confirmed_rate=det,confirmed_localized_rate=loc,peak_inside_rate=peak_in)

def main():
    t0=time.time(); records=v3.load_annotations()
    zcache={z:zipfile.ZipFile(DATA/z) for z in ["UATD_Test_1.zip","UATD_Test_2.zip"]}
    img_label=np.array([1 if any(n=="human body" for n,_ in r["objects"]) else 0 for r in records])
    d=np.load(RES/"cache_base_crops.npz",allow_pickle=True); y,groups=d["y"],d["groups"]
    X=np.load(RES/"cache_base_crop_images.npy")
    runs=[]
    for seed in SEEDS:
        sss=StratifiedShuffleSplit(1,test_size=0.2,random_state=seed)
        trval,test_idx=next(sss.split(np.zeros(len(records)),img_label))
        sss2=StratifiedShuffleSplit(1,test_size=0.25,random_state=seed)
        _,val_rel=next(sss2.split(np.zeros(len(trval)),img_label[trval]))
        val_imgs=set(trval[val_rel]); test_imgs=set(test_idx)
        va=np.array([g in val_imgs for g in groups])
        model=v3.SmallCNN(); model.load_state_dict(torch.load(RES/f"model_stage06_seed{seed}.pt",weights_only=True)); model.eval()
        model=model.to(memory_format=torch.channels_last)
        thr=s08.thr_far_cap(y[va],s08.predict_fast(model,X[va]),0.02)
        rng=np.random.default_rng(seed+999)
        sets={}
        for name,imgs in [("val",val_imgs),("test",test_imgs)]:
            absent_all=[i for i in sorted(imgs) if img_label[i]==0]
            absent=sorted(rng.choice(absent_all,size=min(MAX_ABSENT,len(absent_all)),replace=False).tolist())
            present=[i for i in sorted(imgs) if img_label[i]==1]
            for kind,idxs in [("absent",absent),("present",present)]:
                feats=[]
                for i in idxs:
                    rec=records[i]; img=v3.read_image(rec,zcache)
                    gt=[b for n,b in rec["objects"] if n=="human body"]
                    f=scan_features(img,model,thr,gt); f["image"]=rec["image"]; feats.append(f)
                sets[f"{name}_{kind}"]=feats
                print(seed,name,kind,len(feats),f"t={time.time()-t0:.0f}s",flush=True)
        # grid search on validation only
        best=None
        for peak_thr in np.arange(0.30,0.951,0.05):
            for sup in [1,2,3,5,8,12,20]:
                for marg in [0.0,0.1,0.2,0.3,0.4]:
                    rule=dict(peak_thr=float(round(peak_thr,2)),support_min=int(sup),margin_min=float(marg))
                    e=eval_rule(sets["val_absent"],sets["val_present"],rule)
                    feasible=e["confirmed_localized_rate"]>=0.80
                    score=(1 if feasible else 0, -e["absent_alarm_rate"] if feasible else e["confirmed_localized_rate"]-2*e["absent_alarm_rate"], e["confirmed_localized_rate"])
                    if best is None or score>best[0]: best=(score,rule,e)
        _,rule,val_e=best
        test_e=eval_rule(sets["test_absent"],sets["test_present"],rule)
        # baselines on test: stage08 rule peak>=crop thr; peak>=0.5
        base08=eval_rule(sets["test_absent"],sets["test_present"],dict(peak_thr=float(thr),support_min=0,margin_min=0.0))
        base50=eval_rule(sets["test_absent"],sets["test_present"],dict(peak_thr=0.5,support_min=0,margin_min=0.0))
        runs.append(dict(seed=seed,crop_thr_far2=float(thr),rule=rule,validation=val_e,test=test_e,
            test_baseline_stage08=base08,test_baseline_peak50=base50,
            n={k:len(v) for k,v in sets.items()},
            features={k:[{kk:vv for kk,vv in f.items()} for f in v] for k,v in sets.items()}))
        print(seed,"rule",rule,"val",val_e,"test",test_e,flush=True)
    def agg(path):
        vals=np.array([r[path[0]][path[1]] for r in runs],float)
        return dict(mean=float(vals.mean()),std=float(vals.std(ddof=1)) if len(vals)>1 else 0.0,values=vals.tolist())
    summary=dict(
        test_absent_alarm=agg(("test","absent_alarm_rate")),
        test_false_per_10=agg(("test","false_pins_per_10_scans")),
        test_confirmed_localized=agg(("test","confirmed_localized_rate")),
        test_present_confirmed=agg(("test","present_confirmed_rate")),
        test_peak_inside=agg(("test","peak_inside_rate")),
        baseline08_absent_alarm=agg(("test_baseline_stage08","absent_alarm_rate")),
        baseline08_confirmed_localized=agg(("test_baseline_stage08","confirmed_localized_rate")),
        val_absent_alarm=agg(("validation","absent_alarm_rate")),
        val_confirmed_localized=agg(("validation","confirmed_localized_rate")))
    out=dict(stage="0.9 confirmation policy (validation-tuned, test once)",
        method="Rule: heatmap peak>=peak_thr AND support (#windows>=FAR2 crop thr within 96px of peak)>=support_min AND peak-median margin>=margin_min. Grid searched on validation scans only (80 absent sample + all present/seed); test evaluated once (80 absent + all present/seed).",
        limits="Single still scans: support/margin are persistence proxies, not temporal persistence. UATD lake clutter not surf. Present n~30/seed, wide CIs. Absent sampled 80/seed.",
        goal="<1 false pin/10 scans (absent alarm <10%) while keeping confirmed-localized high",
        seeds=SEEDS,summary=summary,runs=runs,runtime_s=round(time.time()-t0,1))
    (RES/("metrics_stage09_confirmation.json" if len(SEEDS)==3 else f"metrics_stage09_seed{SEEDS[0]}.json")).write_text(json.dumps(out,indent=2))
    # dashboard
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    labels=["Stage0.8\npeak>=crop thr","Stage0.9\nconfirmed rule"]
    fa=[summary["baseline08_absent_alarm"]["mean"]*100,summary["test_absent_alarm"]["mean"]*100]
    fae=[summary["baseline08_absent_alarm"]["std"]*100,summary["test_absent_alarm"]["std"]*100]
    axes[0].bar(labels,fa,yerr=fae,capsize=5,color=["#fb923c","#34d399"]); axes[0].axhline(10,color="red",ls="--",label="goal <10%")
    axes[0].set_ylabel("absent-scan alarm %"); axes[0].set_title("False alarms (test)"); axes[0].legend()
    loc=[summary["baseline08_confirmed_localized"]["mean"]*100,summary["test_confirmed_localized"]["mean"]*100]
    loce=[summary["baseline08_confirmed_localized"]["std"]*100,summary["test_confirmed_localized"]["std"]*100]
    axes[1].bar(labels,loc,yerr=loce,capsize=5,color=["#fb923c","#38bdf8"])
    axes[1].set_ylabel("confirmed + peak-inside %"); axes[1].set_title("True localization kept (test)"); axes[1].set_ylim(0,105)
    for r in runs:
        axes[2].scatter(r["test"]["absent_alarm_rate"]*100,r["test"]["confirmed_localized_rate"]*100,s=90,label=f"seed {r['seed']}")
    axes[2].axvline(10,color="red",ls="--"); axes[2].set_xlabel("absent alarm %"); axes[2].set_ylabel("confirmed-localized %")
    axes[2].set_title("Per-seed tradeoff"); axes[2].legend(); axes[2].set_ylim(0,105)
    fig.suptitle("Stage 0.9 confirmation policy — validation-tuned, test once (lake data, not surf)",fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG/"stage09_dashboard.png",dpi=160); plt.close(fig)
    print(json.dumps(summary,indent=2)); print("done",time.time()-t0)
if __name__=="__main__": main()
