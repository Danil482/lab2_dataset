"""Follow-up HGB tuning with person-grouped train CV and validation."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from kairos_outreach.metric import campaign_counts
from lab2.data import DEFAULT_DATA, OUT, ROOT, load_frame
from lab2.experiment import metrics, write_json

FOLLOWUP = ROOT / "results" / "lab2_refinement"
BASE = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=5.0, early_stopping=False, random_state=42)
CONFIGS = {
    "hgb_engineered": dict(params=BASE, bags=1),
    "hgb_shallow": dict(params={**BASE,"max_leaf_nodes":7},bags=1),
    "hgb_regularized": dict(params={**BASE,"l2_regularization":20.0,"min_samples_leaf":100},bags=1),
    "hgb_shallow_regularized": dict(params={**BASE,"max_leaf_nodes":7,"l2_regularization":20.0,
                                          "min_samples_leaf":100,"max_iter":400},bags=1),
    "hgb_weighted": dict(params={**BASE,"l2_regularization":10.0,"class_weight":{0:1,1:5}},bags=1),
    "hgb_shallow_weighted": dict(params={**BASE,"max_leaf_nodes":7,"l2_regularization":10.0,
                                       "class_weight":{0:1,1:5}},bags=1),
    "hgb_short": dict(params={**BASE,"max_iter":150},bags=1),
    "hgb_long_regularized": dict(params={**BASE,"max_iter":600,"l2_regularization":20.0,
                                       "min_samples_leaf":100},bags=1),
    "hgb_wider_regularized": dict(params={**BASE,"max_leaf_nodes":31,"l2_regularization":20.0,
                                        "min_samples_leaf":100},bags=1),
    "hgb_person_bagging": dict(params=BASE,bags=5),
}


def fit_models(frame, cols, config):
    models=[]
    people=frame.person.unique()
    for bag in range(config["bags"]):
        rows=frame
        if config["bags"]>1:
            rng=np.random.default_rng(42+bag)
            sampled=rng.choice(people,len(people),replace=True)
            groups=frame.groupby("person",sort=False).indices
            indices=np.concatenate([groups[p] for p in sampled])
            rows=frame.iloc[indices]
        model=HistGradientBoostingClassifier(**config["params"]).fit(rows[cols],rows.label)
        models.append(model)
    return models


def predict(models,frame,cols):
    return np.mean([m.predict_proba(frame[cols])[:,1] for m in models],axis=0)


def run_cv(cache):
    if (FOLLOWUP/"cv.json").exists(): raise SystemExit("Training CV already completed")
    frame=cache["frame"]; train=frame[frame.split=="train"].reset_index(drop=True)
    cols=cache["numeric_columns"]
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    folds=list(splitter.split(train[cols],train.label,train.person))
    for a,b in folds:
        assert not set(train.iloc[a].person)&set(train.iloc[b].person)
    records={}
    for name,config in CONFIGS.items():
        started=time.monotonic(); fold_auc=[]; concordant=twos=0.0
        for fold,(a,b) in enumerate(folds):
            fit,hold=train.iloc[a],train.iloc[b]
            models=fit_models(fit,cols,config); score=predict(models,hold,cols)
            counts=campaign_counts(hold.label,score,hold.campaign)
            c=float(counts.concordant.sum()); t=float(counts.twos.sum())
            concordant+=c; twos+=t; fold_auc.append(c/t)
            print(f"{name} fold {fold+1}: {c/t:.6f}",flush=True)
        records[name]=dict(config=config,cv_auc=concordant/twos,fold_auc=fold_auc,
            seconds=time.monotonic()-started,comparisons=int(twos))
        print(f"{name}: pooled train CV AUC {concordant/twos:.6f}",flush=True)
        write_json(FOLLOWUP/"cv_progress.json",records)
    write_json(FOLLOWUP/"cv.json",dict(signature=cache["signature"],folds=3,group="person",
        screening="Top three by pooled within-fold campaign AUC; validation chooses final model",
        original_test_already_observed=True,models=records))


def validate(cache):
    if (FOLLOWUP/"selection.json").exists(): raise SystemExit("Follow-up selection already frozen")
    cv=json.loads((FOLLOWUP/"cv.json").read_text())
    assert cv["signature"]==cache["signature"]
    top=sorted(cv["models"],key=lambda n:cv["models"][n]["cv_auc"],reverse=True)[:3]
    frame=cache["frame"]; train=frame[frame.split=="train"]; val=frame[frame.split=="val"]
    cols=cache["numeric_columns"]
    original=json.loads((OUT/"selection.json").read_text())
    records={"hgb_engineered":dict(auc=original["auc"],ci95=original["ci95"],
        campaigns=original["campaigns"],pairs=original["pairs"],replies=original["replies"])}
    for name in top:
        if name=="hgb_engineered": continue
        models=fit_models(train,cols,CONFIGS[name]); score=predict(models,val,cols)
        records[name]=metrics(val,score)
        print(f"{name}: validation AUC {records[name]['auc']:.6f}",flush=True)
    name=max(records,key=lambda n:records[n]["auc"])
    selection=dict(name=name,signature=cache["signature"],screened_by_cv=top,
        original_test_already_observed=True,original_model_retained=name=="hgb_engineered",
        criterion="validation AUC among train-CV-screened candidates and original winner",
        validation=records[name],config=CONFIGS[name])
    write_json(FOLLOWUP/"validation.json",records)
    write_json(FOLLOWUP/"selection.json",selection)
    print(json.dumps(selection,indent=2),flush=True)


def export(cache):
    cv=json.loads((FOLLOWUP/"cv.json").read_text())
    selection=json.loads((FOLLOWUP/"selection.json").read_text())
    validation=json.loads((FOLLOWUP/"validation.json").read_text())
    if not selection["original_model_retained"]:
        raise SystemExit("Validation selected a different model; original submission preserved.")
    records=json.loads((OUT/"validation_results.json").read_text())
    original=json.loads((OUT/"final_test.json").read_text())
    rows=[]
    for name,r in records.items():
        rows.append(dict(model=name,split="val",auc=r["auc"],ci95_low=r["ci95"][0],
            ci95_high=r["ci95"][1],pairs=r["pairs"],replies=r["replies"],campaigns=r["campaigns"]))
    for name,r in (("baseline",original["baseline_same_test"]),(original["selected_model"],original["test"])):
        rows.append(dict(model=name,split="test",auc=r["auc"],ci95_low=r["ci95"][0],
            ci95_high=r["ci95"][1],pairs=r["pairs"],replies=r["replies"],campaigns=r["campaigns"]))
    train=cache["frame"].query("split == 'train'")
    for name,r in cv["models"].items():
        rows.append(dict(model=name,split="train_cv",auc=r["cv_auc"],pairs=len(train),
            replies=int(train.label.sum()),comparisons=r["comparisons"],
            **{f"fold_{i+1}_auc":a for i,a in enumerate(r["fold_auc"])}))
    for name,r in validation.items():
        if name in records: continue
        rows.append(dict(model=name,split="val",auc=r["auc"],ci95_low=r["ci95"][0],
            ci95_high=r["ci95"][1],pairs=r["pairs"],replies=r["replies"],campaigns=r["campaigns"]))
    submission=ROOT/"submission"
    comparison=pd.DataFrame(rows)
    for column in ("pairs","replies","campaigns","comparisons"):
        comparison[column]=comparison[column].astype("Int64")
    comparison.to_csv(submission/"comparison.csv",index=False)
    best=max(cv["models"],key=lambda n:cv["models"][n]["cv_auc"])
    original["followup"]=dict(original_test_already_observed=True,folds=3,group="person",
        configurations=len(cv["models"]),metric="Pooled within-fold within-campaign AUC",
        current_model_cv_auc=cv["models"]["hgb_engineered"]["cv_auc"],
        best_cv_model=best,best_cv_auc=cv["models"][best]["cv_auc"],
        validation_auc={n:r["auc"] for n,r in validation.items()},
        original_model_retained=True,test_not_repeated=True)
    write_json(FOLLOWUP/"summary.json",original)
    print(f"Exported {len(rows)} comparison rows; original predictions and test results preserved.")


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--data",default=DEFAULT_DATA)
    p.add_argument("--stage",required=True,choices=["cv","validate","export"])
    args=p.parse_args(); FOLLOWUP.mkdir(parents=True,exist_ok=True)
    cache=load_frame(args.data)
    if (FOLLOWUP/"selection.json").exists() and args.stage in ("cv","validate"):
        raise SystemExit("Follow-up selection is frozen")
    {"cv":run_cv,"validate":validate,"export":export}[args.stage](cache)


if __name__=="__main__": main()
