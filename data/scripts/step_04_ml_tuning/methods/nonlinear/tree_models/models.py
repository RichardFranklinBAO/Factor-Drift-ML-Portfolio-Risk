"""Locked TREE RF / HistGB / XGB learners; validation-only.

The accompanying JSON protocol was frozen before the first TREE fit.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

from src.nonlinear.linear_models.baselines import training_rows


ALLOWED_MODELS = ("RF", "HistGB", "XGB")
META_COLS = ["portfolio_id", "portfolio_order", "target_month", "sample_split", "decision_date", "max_feature_raw_date", "target_first_day", "target_last_day", "label_available_at", "target_variance"]


def read_lock(path: Path, panel_path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    sha = hashlib.sha256(Path(panel_path).read_bytes()).hexdigest()
    if sha != cfg["source_panel_sha256"]:
        raise ValueError(f"FEATURE input panel hash mismatch: {sha}")
    if cfg["n_A_candidates"] != 12 or cfg["n_B_models"] != 3 or cfg["prediction_floor"] != 1e-10:
        raise ValueError("Unapproved configuration")
    if sklearn.__version__ != cfg["library_pin_at_authoring"]["scikit_learn"] or xgboost.__version__ != cfg["library_pin_at_authoring"]["xgboost"]:
        raise RuntimeError("TREE pinned ML library version mismatch")
    return cfg


def load_historical_panel(path: Path, cfg: dict) -> pd.DataFrame:
    # The approved FEATURE CSV is chronological 25 rows / calendar month. Read ONLY
    # the first 5,400 rows; even 2018--2025 evaluation labels never enter RAM.
    fields = list(dict.fromkeys(META_COLS + cfg["A_features"] + cfg["B_extra_features"]))
    df = pd.read_csv(path, usecols=fields, nrows=5400)
    df = df.sort_values(["target_month", "portfolio_order"], kind="stable").reset_index(drop=True)
    if len(df) != 5400 or df.target_month.nunique() != 216:
        raise ValueError("2017 historical training/validation boundary invalid")
    months = df.target_month.drop_duplicates().to_list()
    if months != pd.period_range("2000-01", "2017-12", freq="M").astype(str).to_list():
        raise ValueError("Calendar-month order differs from approved FEATURE series")
    if df.groupby("target_month").size().ne(25).any():
        raise ValueError("25 portfolios per month required")
    if (df[df.sample_split.eq("development")].target_month.max() != "2011-12" or
        df[df.sample_split.eq("validation")].target_month.min() != "2012-01"):
        raise ValueError("Split boundary corrupted")
    if df["portfolio_order"].unique().tolist() != list(range(25)):
        raise ValueError("Portfolio ordering changed")
    if df.duplicated(["portfolio_order", "target_month"]).any():
        raise ValueError("Duplicate portfolio-month keys")
    if (pd.to_datetime(df.max_feature_raw_date) >= pd.to_datetime(df.target_first_day)).any():
        raise ValueError("Input feature leakage")
    if (pd.to_datetime(df.label_available_at) < pd.to_datetime(df.target_last_day)).any():
        raise ValueError("Invalid label-availability date")
    features = cfg["A_features"] + cfg["B_extra_features"]
    if len(cfg["A_features"]) != 10 or len(cfg["B_extra_features"]) != 2 or len(set(features)) != 12:
        raise ValueError("Changed A/B feature contract")
    arr = df[features + ["target_variance"]].to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (df.target_variance <= 0).any():
        raise ValueError("Nonfinite or nonpositive training data")
    if df.groupby("target_month")[cfg["B_extra_features"]].nunique().max().max() != 1:
        raise ValueError("Shared drift feature should be identical across 25 portfolios")
    return df


def candidate_grid(cfg: dict, family: str) -> list[dict]:
    p = cfg["models"][family]
    if family == "RF":
        return [dict(max_depth=d, min_samples_leaf=l) for d,l in itertools.product(p["max_depth"],p["min_samples_leaf"])]
    if family == "HistGB":
        return [dict(max_leaf_nodes=n, l2_regularization=r) for n,r in itertools.product(p["max_leaf_nodes"],p["l2_regularization"])]
    if family == "XGB":
        return [dict(max_depth=d, min_child_weight=w) for d,w in itertools.product(p["max_depth"],p["min_child_weight"])]
    raise ValueError("Unapproved model family")


def candidate_id(family: str, params: dict) -> str:
    if family == "RF": return f"RF[depth={params['max_depth']},leaf={params['min_samples_leaf']}]"
    if family == "HistGB": return f"HistGB[leaves={params['max_leaf_nodes']},l2={params['l2_regularization']}]"
    if family == "XGB": return f"XGB[depth={params['max_depth']},child={params['min_child_weight']}]"
    raise ValueError(family)


def learner(cfg: dict, family: str, hp: dict):
    if hp not in candidate_grid(cfg, family):
        raise ValueError(f"Unapproved hyperparameters for {family}: {hp}")
    p = cfg["models"][family]
    if family == "RF":
        return RandomForestRegressor(
            n_estimators=p["n_estimators"], criterion=p["criterion"], bootstrap=p["bootstrap"],
            max_features=p["max_features"], max_depth=hp["max_depth"],
            min_samples_leaf=hp["min_samples_leaf"], random_state=p["random_state"],
            n_jobs=p["n_jobs"])
    if family == "HistGB":
        return HistGradientBoostingRegressor(
            loss=p["loss"], max_iter=p["max_iter"], learning_rate=p["learning_rate"],
            min_samples_leaf=p["min_samples_leaf"], early_stopping=p["early_stopping"],
            max_leaf_nodes=hp["max_leaf_nodes"], l2_regularization=hp["l2_regularization"],
            random_state=p["random_state"])
    if family == "XGB":
        return XGBRegressor(
            objective=p["objective"], n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
            max_depth=hp["max_depth"], min_child_weight=hp["min_child_weight"],
            subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
            tree_method=p["tree_method"], device=p["device"], random_state=p["random_state"],
            n_jobs=p["n_jobs"], reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"],
            gamma=p["gamma"], validate_parameters=p["validate_parameters"], verbosity=p["verbosity"])
    raise ValueError(family)


def create_forecast_rows(valid: pd.DataFrame, raw: np.ndarray, family: str, hp: dict,
                         features: str, year: int, floor: float) -> pd.DataFrame:
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    if len(raw) != len(valid) or not np.isfinite(raw).all():
        raise ValueError("Nonfinite/mismatched ML prediction")
    p = np.maximum(raw, floor)
    d = valid[META_COLS].copy()
    d["family"] = family
    d["featureset"] = features
    d["candidate"] = candidate_id(family,hp)
    d["refit_year"] = year
    d["training_label_cutoff"] = f"{year-1}-12-31"
    d["hyperparameters_json"] = json.dumps(hp,sort_keys=True,separators=(",", ":"))
    d["prediction_variance_raw"] = raw
    d["prediction_variance"] = p
    d["was_clipped"] = raw < floor
    d["was_nonpositive_raw"] = raw <= 0
    y = d.target_variance.to_numpy(dtype=float)
    d["qlike"] = np.log(p) + y/p
    d["absolute_error"] = np.abs(y-p)
    d["squared_error"] = (y-p)**2
    if (d.decision_date >= d.target_first_day).any():
        raise ValueError("Non-as-of forecast detected")
    return d


def train_validate(data: pd.DataFrame, cfg: dict, family: str, hp: dict, features: str):
    if features not in ("A", "B"):
        raise ValueError("Invalid feature set")
    cols = list(cfg["A_features"]) + (list(cfg["B_extra_features"]) if features == "B" else [])
    out, logs = [], []
    for year in range(2012,2018):
        train = training_rows(data,year)
        validation = data[data.target_month.str.startswith(str(year))].copy()
        if (len(validation) != 300 or train.target_month.max() != f"{year-1}-12" or
            train.label_available_at.max() > f"{year-1}-12-31"):
            raise ValueError("Annual fit uses unavailable labels")
        model = learner(cfg,family,hp)
        t0 = perf_counter()
        model.fit(train[cols].to_numpy(dtype=float),train.target_variance.to_numpy(dtype=float))
        elapsed = perf_counter()-t0
        raw = model.predict(validation[cols].to_numpy(dtype=float))
        d = create_forecast_rows(validation,raw,family,hp,features,year,cfg["prediction_floor"])
        logs.append({
            "family":family,"candidate":candidate_id(family,hp),"featureset":features,
            "hyperparameters_json":json.dumps(hp,sort_keys=True,separators=(",", ":")),
            "fit_at_january":f"{year}-01", "training_label_cutoff":f"{year-1}-12-31",
            "last_completed_training_target_month":train.target_month.max(),
            "last_available_training_label_date":train.label_available_at.max(),
            "n_training_months":int(train.target_month.nunique()),
            "n_training_portfolio_month_rows":len(train),"n_forecast_months":12,"n_forecast_rows":len(validation),
            "n_predictors":len(cols),"predictors":"|".join(cols),
            "n_clipped":int(d.was_clipped.sum()),"n_raw_nonpositive":int(d.was_nonpositive_raw.sum()),
            "fit_seconds":round(elapsed,6),"model_random_seed":cfg["refit_seeds"]["random_state"],
        })
        out.append(d)
    return pd.concat(out,ignore_index=True), logs


def summarize(predict: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    monthly = (predict.groupby(["family","featureset","candidate","target_month"],sort=True)
                .agg(qlike=("qlike","mean"),mae=("absolute_error","mean"),mse=("squared_error","mean"),
                     n_rows=("portfolio_order","size"),n_clipped=("was_clipped","sum"),
                     n_nonpositive_raw=("was_nonpositive_raw","sum"))
                .reset_index().sort_values(["family","featureset","candidate","target_month"],kind="stable"))
    if monthly.n_rows.ne(25).any():
        raise ValueError("No equal-month 25 portfolio evaluation")
    scores = (monthly.groupby(["family","featureset","candidate"],sort=True)
              .agg(qlike_month_equal=("qlike","mean"),mae_month_equal=("mae","mean"),
                   mse_month_equal=("mse","mean"),n_validation_months=("target_month","size"),
                   n_clipped=("n_clipped","sum"),n_raw_nonpositive=("n_nonpositive_raw","sum"))
              .reset_index())
    scores["n_forecast_rows"] = scores.n_validation_months * 25
    scores["clip_fraction"] = scores.n_clipped/scores.n_forecast_rows
    return monthly, scores


def compare_selected(selected_pred:pd.DataFrame,linear_models_path:Path)->tuple[pd.DataFrame,pd.DataFrame]:
    linear_models = pd.read_csv(linear_models_path)
    keep = ["EWMA40", "HAR_Ridge[alpha=0.1]", "Ridge_FullA[alpha=10]"]
    linear_models=linear_models[linear_models.candidate.isin(keep)].copy()
    linear_models["model_name"] = linear_models.candidate.map({"EWMA40":"EWMA40", "HAR_Ridge[alpha=0.1]":"HAR-Ridge", "Ridge_FullA[alpha=10]":"Ridge-FullA"})
    ml = selected_pred.copy()
    ml["model_name"] = ml.family + "-" + ml.featureset
    cols=["model_name","target_month","portfolio_order","target_variance","prediction_variance","qlike","absolute_error","squared_error"]
    total=pd.concat([ml[cols],linear_models[cols]],ignore_index=True)
    monthly=(total.groupby(["model_name","target_month"],sort=True)
             .agg(qlike=("qlike","mean"),mae=("absolute_error","mean"),mse=("squared_error","mean"),
                  n_portfolios=("portfolio_order","size"))
             .reset_index())
    if len(monthly) != 72*9 or monthly.n_portfolios.ne(25).any():
        raise ValueError("Unexpected model/month comparison count")
    overall=(monthly.groupby("model_name",sort=True)
             .agg(qlike=("qlike","mean"),mae=("mae","mean"),mse=("mse","mean"),months=("target_month","size"))
             .reset_index().sort_values(["qlike","model_name"],kind="stable"))
    comparisons=[("H1_primary_XGB-A_minus_Ridge-FullA","XGB-A","Ridge-FullA"),
                 ("H2_primary_XGB-B_minus_XGB-A","XGB-B","XGB-A"),
                 ("H2_secondary_RF-B_minus_RF-A","RF-B","RF-A"),
                 ("H2_secondary_HistGB-B_minus_HistGB-A","HistGB-B","HistGB-A"),
                 ("context_XGB-A_minus_EWMA40","XGB-A","EWMA40"),
                 ("context_XGB-A_minus_HAR-Ridge","XGB-A","HAR-Ridge")]
    piv=monthly.pivot(index="target_month",columns="model_name",values="qlike")
    if piv.isna().any().any():
        raise ValueError("Missing paired month")
    diffs=pd.DataFrame({"target_month":piv.index.to_numpy()})
    for name,a,b in comparisons:
        diffs[name]=piv[a].to_numpy()-piv[b].to_numpy()
    return overall, diffs


def run(panel_path:Path,config_path:Path,linear_models_path:Path,out:Path,
        only_selected:Path|None=None)->dict:
    cfg=read_lock(config_path,panel_path)
    historical=load_historical_panel(panel_path,cfg)
    selection={}
    if only_selected is not None:
        chosen=pd.read_csv(only_selected)
        if set(chosen.family) != set(ALLOWED_MODELS):
            raise ValueError("Selected hyperparameter file contains wrong families")
        for row in chosen.itertuples():
            selection[row.family]=json.loads(row.hyperparameters_json)
            if selection[row.family] not in candidate_grid(cfg,row.family):
                raise ValueError("Unapproved selected hyperparameters")

    all_A=[]
    all_B=[]
    fit_logs=[]
    if only_selected is None:
        for family in ALLOWED_MODELS:
            for hp in candidate_grid(cfg,family):
                print(f"FIT {family} A {candidate_id(family,hp)}",flush=True)
                preds,logs=train_validate(historical,cfg,family,hp,"A")
                all_A.append(preds)
                fit_logs.extend(logs)
        candidate_predictions=pd.concat(all_A,ignore_index=True)
        candidate_predictions=candidate_predictions.sort_values(["family","candidate","target_month","portfolio_order"],kind="stable").reset_index(drop=True)
        a_month, a_scores=summarize(candidate_predictions)
        if len(candidate_predictions)!=21600 or len(a_scores)!=12:
            raise ValueError("12 A candidates' 21600 forecasts required")
        chosen=[]
        for family in ALLOWED_MODELS:
            subset=a_scores[(a_scores.family==family)&(a_scores.featureset=="A")]
            best=subset.sort_values(["qlike_month_equal","candidate"],kind="stable").iloc[0]
            hp=next(hp for hp in candidate_grid(cfg,family) if candidate_id(family,hp)==best.candidate)
            selection[family]=hp
            chosen.append({"family":family,"selected_A_candidate":best.candidate,
                           "hyperparameters_json":json.dumps(hp,sort_keys=True,separators=(",", ":")),
                           "selected_qlike":float(best.qlike_month_equal),
                           "validation_months":72,
                           "selection_rule":"A-only minimum calendar-month equal 25-portfolio QLIKE",
                           "B_separate_tuning":False})
        selected_df=pd.DataFrame(chosen)
    else:
        selected_df=pd.read_csv(only_selected)
        for family in ALLOWED_MODELS:
            hp=selection[family]
            print(f"INDEPENDENT REFIT {family} selected A",flush=True)
            p,logs=train_validate(historical,cfg,family,hp,"A")
            all_A.append(p);fit_logs.extend(logs)
        candidate_predictions=pd.concat(all_A,ignore_index=True)
        a_month,a_scores=summarize(candidate_predictions)

    for family in ALLOWED_MODELS:
        hp=selection[family]
        print(f"FIT {family} B with frozen A-selected {candidate_id(family,hp)}",flush=True)
        preds,logs=train_validate(historical,cfg,family,hp,"B")
        all_B.append(preds);fit_logs.extend(logs)
    b_predictions=pd.concat(all_B,ignore_index=True)
    selected_A=candidate_predictions.merge(selected_df[["family","selected_A_candidate"]],left_on=["family","candidate"],right_on=["family","selected_A_candidate"],how="inner")
    selected_A=selected_A.drop(columns=["selected_A_candidate"])
    ab_selected=pd.concat([selected_A,b_predictions],ignore_index=True)
    ab_selected=ab_selected.sort_values(["family","featureset","target_month","portfolio_order"],kind="stable").reset_index(drop=True)
    b_month,b_scores=summarize(b_predictions)
    overall,pairs=compare_selected(ab_selected,linear_models_path)
    refits=pd.DataFrame(fit_logs).sort_values(["family","featureset","candidate","fit_at_january"],kind="stable").reset_index(drop=True)
    if len(ab_selected) != 10800 or ab_selected.groupby(["family","featureset"]).size().ne(1800).any():
        raise ValueError("Selected A/B pairing failed")
    for family in ALLOWED_MODELS:
        a=ab_selected[(ab_selected.family==family)&(ab_selected.featureset=="A")]
        b=ab_selected[(ab_selected.family==family)&(ab_selected.featureset=="B")]
        k=["target_month","portfolio_order","target_variance","decision_date","target_first_day","label_available_at","refit_year","training_label_cutoff","hyperparameters_json"]
        if not a[k].reset_index(drop=True).equals(b[k].reset_index(drop=True)):
            raise ValueError("A/B differs in rows, dates, targets, or hyperparameters")
    hashes={}
    outputs={
        "forecasts/TREE_VALIDATION_A_ALL_CANDIDATES.csv":candidate_predictions,
        "forecasts/TREE_VALIDATION_AB_SELECTED.csv":ab_selected,
        "tables/TREE_VALIDATION_A_MONTHLY_SCORES.csv":a_month,
        "tables/TREE_VALIDATION_A_CANDIDATE_SCORES.csv":a_scores,
        "tables/TREE_SELECTED_HYPERPARAMETERS.csv":selected_df,
        "tables/TREE_VALIDATION_B_MONTHLY_SCORES.csv":b_month,
        "tables/TREE_VALIDATION_B_SCORES.csv":b_scores,
        "tables/TREE_VALIDATION_OVERALL_LINEAR_COMPARISON.csv":overall,
        "tables/TREE_VALIDATION_PAIRED_MONTHLY_DIFFERENCES.csv":pairs,
        "audit/TREE_ANNUAL_FIT_LOG.csv":refits,
    }
    for name,df in outputs.items():
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(target,index=False,float_format="%.17g",na_rep="")
        hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    f=(out/"audit/TREE_RUN_SUMMARY.json")
    summary={
        "status":"PASS", "protocol_sha256":hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "n_historical_rows_read":len(historical),"last_label_used":"2017-12",
        "validation_months":72,"n_portfolios":25,"n_A_candidates":len(a_scores),
        "n_A_candidate_predictions":len(candidate_predictions),
        "n_selected_AB_predictions":len(ab_selected),
        "n_annual_fits":len(refits),
        "n_A_clips":int(candidate_predictions.was_clipped.sum()),
        "n_selected_B_clips":int(b_predictions.was_clipped.sum()),
        "max_candidate_clip_fraction":float(a_scores.clip_fraction.max()),
        "selected":selection,"output_hashes":hashes,
        "validated_against_LINEAR_frozen_comparators":True,
        "2018_2025_ML_scoring_performed":False,"2026_outcomes_loaded":False,
        "python":platform.python_version(),"sklearn":sklearn.__version__,"xgboost":xgboost.__version__,
    }
    f.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,default=Path('outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'))
    parser.add_argument('--config',type=Path,default=Path('configs/nonlinear/TREE_MODEL_PROTOCOL.json'))
    parser.add_argument('--linear_models',type=Path,default=Path('outputs/nonlinear/forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv'))
    parser.add_argument('--out',type=Path,default=Path('outputs/nonlinear'))
    parser.add_argument('--only-selected',type=Path,default=None)
    args=parser.parse_args()
    print(json.dumps(run(args.panel,args.config,args.linear_models,args.out,args.only_selected),indent=2))

if __name__=='__main__': main()
