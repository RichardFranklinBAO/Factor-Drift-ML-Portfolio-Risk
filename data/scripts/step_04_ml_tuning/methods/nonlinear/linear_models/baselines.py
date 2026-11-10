"""Precommitted LINEAR *linear and historical* variance baselines.

No 2018+ evaluation or B-predictor fitting. FEATURE features and targets only.
Usage: python -m src.nonlinear.linear_models.baselines --panel outputs/nonlinear/tables/FEATURE_ML_PANEL.csv
       --config configs/nonlinear/LINEAR_MODEL_CONFIGS.json --out outputs/nonlinear
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CANDIDATES = [("HAR_OLS", None), ("HAR_Ridge", 0.1), ("HAR_Ridge", 1.0),
              ("HAR_Ridge", 10.0), ("Ridge_FullA", 0.1),
              ("Ridge_FullA", 1.0), ("Ridge_FullA", 10.0)]
FIXED = [("Persistence", None), ("Rolling250", None), ("EWMA40", None)]
FEATURE_SHA_KEY = "data_source_sha256"


def load_protocol(panel_path: Path, config_path: Path) -> dict:
    config = json.loads(config_path.read_text())
    if hashlib.sha256(panel_path.read_bytes()).hexdigest() != config[FEATURE_SHA_KEY]:
        raise ValueError("FEATURE panel SHA256 differs from pre-registered config")
    assert config["validation_period"] == ["2012-01", "2017-12"]
    assert config["prediction_floor"] == 1e-10
    assert config["estimated"]["HAR_Ridge"]["alpha_grid"] == [0.1, 1, 10]
    assert config["estimated"]["Ridge_FullA"]["alpha_grid"] == [0.1, 1, 10]
    return config


def input_data(panel_path: Path, config: dict) -> pd.DataFrame:
    # Read only needed columns, then hard-stop observations strictly before 2018.
    needed = ["portfolio_id", "portfolio_order", "target_month", "sample_split",
              "decision_date", "target_first_day", "target_last_day",
              "label_available_at", "max_feature_raw_date", "target_variance"]
    needed += list(config["full_A_predictors"])
    frame = pd.read_csv(panel_path, usecols=needed)
    frame = frame.loc[frame.target_month.le("2017-12")].copy()
    frame = frame.sort_values(["target_month", "portfolio_order"], kind="stable").reset_index(drop=True)
    if frame.shape != (5400, len(needed)) or frame.target_month.nunique() != 216:
        raise ValueError("Development + validation rows are not 2000–2017 / 5400 rows")
    if set(frame.sample_split) != {"development", "validation"}:
        raise ValueError("Unexpected sample splits")
    if frame.groupby("target_month").size().ne(25).any():
        raise ValueError("Every month must contain 25 portfolios")
    if frame.duplicated(["portfolio_order", "target_month"]).any():
        raise ValueError("Duplicate portfolio-month")
    if (pd.to_datetime(frame.max_feature_raw_date) >= pd.to_datetime(frame.target_first_day)).any():
        raise ValueError("Feature after beginning of target")
    if not np.isfinite(frame[list(config["full_A_predictors"])+["target_variance"]].to_numpy(float)).all():
        raise ValueError("Nonfinite input")
    if frame.target_variance.le(0).any():
        raise ValueError("Nonpositive observed squared-return target")
    if tuple(frame.portfolio_order.unique()) != tuple(range(25)):
        raise ValueError("Portfolio order incorrect")
    return frame


def model_name(model: str, alpha: float | None) -> str:
    return model if alpha is None else f"{model}[alpha={alpha:g}]"


def build_regressor(model: str, alpha: float | None) -> Pipeline:
    if model == "HAR_OLS":
        if alpha is not None: raise ValueError("OLS has no alpha")
        learner = LinearRegression(fit_intercept=True, copy_X=True, n_jobs=1)
    elif model in {"HAR_Ridge", "Ridge_FullA"}:
        if alpha not in (0.1, 1.0, 10.0): raise ValueError("Unapproved Ridge alpha")
        learner = Ridge(alpha=alpha, fit_intercept=True, solver="svd", copy_X=True,
                        tol=1e-4, positive=False)
    else:
        raise ValueError("Invalid linear model")
    return Pipeline([("scale", StandardScaler(with_mean=True, with_std=True, copy=True)),
                     ("model", learner)])


def train_cutoff_for_year(year: int) -> str:
    if year < 2012 or year > 2017: raise ValueError("Non-validated year")
    return f"{year-1}-12-31"


def training_rows(data: pd.DataFrame, year: int) -> pd.DataFrame:
    cutoff = train_cutoff_for_year(year)
    eligible = data.loc[(data.target_month.le(f"{year-1}-12")) &
                        (data.label_available_at.le(cutoff)) &
                        (data.target_month.ge("2000-01"))].copy()
    if eligible.target_month.nunique() != 144 + 12*(year-2012):
        raise AssertionError("Train-month count not expanding by twelve every January")
    if eligible.groupby("target_month").size().ne(25).any():
        raise AssertionError("Training rows incorrectly grouped")
    if pd.to_datetime(eligible.label_available_at).max() > pd.Timestamp(cutoff):
        raise AssertionError("Future target entered January refit")
    return eligible


def _score(records: pd.DataFrame) -> pd.DataFrame:
    a = records.copy()
    v = a.prediction_variance.to_numpy(dtype=np.float64)
    y = a.target_variance.to_numpy(dtype=np.float64)
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("QLIKE requires finite positive forecasts")
    a["qlike"] = np.log(v) + y / v
    a["absolute_error"] = np.abs(y-v)
    a["squared_error"] = (y-v)**2
    return a


def forecast_validation(data: pd.DataFrame, config: dict) -> tuple[pd.DataFrame,pd.DataFrame]:
    floor = float(config["prediction_floor"])
    har = list(config["har_predictors"])
    full_a = list(config["full_A_predictors"])
    if har != ["own_sq_mean_20", "own_sq_mean_60", "own_sq_mean_250"]:
        raise ValueError("Changed locked HAR features")
    if len(full_a) != 10 or any(s not in full_a for s in har):
        raise ValueError("Ridge-FullA no longer matches A predictor set")

    outputs = []
    logs = []
    prev_month = data.loc[:, ["portfolio_order", "target_month", "target_variance"]].copy()
    prev_month["next_target_month"] = (pd.PeriodIndex(prev_month.target_month,freq="M")+1).astype(str)
    prev_lookup = prev_month.set_index(["next_target_month","portfolio_order"]).target_variance

    for year in range(2012,2018):
        train = training_rows(data, year)
        valid = data.loc[data.target_month.str.startswith(str(year))].copy()
        fit_end_month = f"{year-1}-12"
        cutoff = train_cutoff_for_year(year)
        if len(valid) != 300: raise AssertionError("Expected 12 validation months x 25 portfolios")
        assert (valid.max_feature_raw_date < valid.target_first_day).all()
        assert (valid.target_month > fit_end_month).all()

        # Three historically available, no-fitting baselines; the previous-month
        # label is looked up only from the previous completed calendar month.
        for method,_ in FIXED:
            if method == "Persistence":
                raw = np.array([prev_lookup.loc[(m,int(i))] for m,i in
                                zip(valid.target_month,valid.portfolio_order)],dtype=float)
            elif method == "Rolling250": raw = valid.own_sq_mean_250.to_numpy(dtype=float)
            else: raw = valid.own_ewma_sq_hl40.to_numpy(dtype=float)
            outputs.append(_rows_for_candidate(valid,method,None,raw,floor,year))

        # Annual January refit for all predeclared estimator-alpha candidates.
        for model,alpha in CANDIDATES:
            predictors = har if model in {"HAR_OLS","HAR_Ridge"} else full_a
            regressor = build_regressor(model,alpha)
            t0=perf_counter()
            x_train=train[predictors].to_numpy(dtype=float)
            y_train=train.target_variance.to_numpy(dtype=float)
            regressor.fit(x_train,y_train)
            elapsed=perf_counter()-t0
            raw=regressor.predict(valid[predictors].to_numpy(dtype=float))
            scale=regressor.named_steps["scale"]
            fitted=regressor.named_steps["model"]
            logs.append({
                "model":model,"alpha":alpha,"candidate":model_name(model,alpha),
                "fit_at_january":f"{year}-01","training_cutoff":cutoff,
                "max_training_target_month":train.target_month.max(),
                "max_training_label_available_at":train.label_available_at.max(),
                "n_training_months":int(train.target_month.nunique()),
                "n_training_portfolio_month_rows":len(train),
                "n_validation_months_in_refit_year":12,"n_validation_rows_in_refit_year":len(valid),
                "fit_seconds":round(elapsed,6),
                "features": "|".join(predictors),"n_features":len(predictors),
                "scaler_mean":"|".join(format(v,'.17g') for v in scale.mean_),
                "scaler_scale":"|".join(format(v,'.17g') for v in scale.scale_),
                "regressor_intercept":float(fitted.intercept_),
                "regressor_coefficients":"|".join(format(v,'.17g') for v in fitted.coef_),
                "intercept_penalized":False,"n_raw_negative_or_zero":int(np.sum(raw<=0)),
                "n_clipped":int(np.sum(raw < floor)),
            })
            outputs.append(_rows_for_candidate(valid,model,alpha,raw,floor,year))

    prediction=pd.concat(outputs,ignore_index=True)
    prediction=prediction.sort_values(["candidate","target_month","portfolio_order"],kind="stable").reset_index(drop=True)
    if len(prediction)!=10*72*25 or prediction.candidate.nunique()!=10:
        raise AssertionError("Unexpected validation prediction count")
    prediction=_score(prediction)
    refit_logs=pd.DataFrame(logs).sort_values(["candidate","fit_at_january"],kind="stable").reset_index(drop=True)
    return prediction,refit_logs


def _rows_for_candidate(valid:pd.DataFrame, model:str, alpha:float|None,
                        raw:np.ndarray, floor:float, year:int)->pd.DataFrame:
    raw=np.asarray(raw,dtype=float).reshape(-1)
    if len(raw)!=len(valid): raise ValueError("Prediction shape")
    if not np.isfinite(raw).all():raise ValueError("Nonfinite predicted variance: hard failure")
    clipped=raw<floor
    result=valid.loc[:,["portfolio_order","portfolio_id","target_month","decision_date",
                         "target_first_day","target_last_day","target_variance"]].copy()
    result["model"]=model
    result["alpha"]=alpha
    result["candidate"]=model_name(model,alpha)
    result["refit_year"]=year
    result["training_label_cutoff"]=train_cutoff_for_year(year) if model not in dict(FIXED) else "no_model_fitting"
    result["prediction_variance_raw"]=raw
    result["prediction_variance"]=np.maximum(raw,floor)
    result["was_clipped"]=clipped
    result["was_nonpositive_raw"]=raw<=0
    if ((result.decision_date >= result.target_first_day) | (result.target_first_day > result.target_last_day)).any():
        raise AssertionError("Forecast formed too late")
    return result


def evaluate_candidates(predict:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    monthly=(predict.groupby(["candidate","model","alpha","target_month"],dropna=False,sort=True)
             .agg(qlike=("qlike","mean"),mae=("absolute_error","mean"),
                  mse=("squared_error","mean"),n_portfolios=("portfolio_order","size"),
                  n_clipped=("was_clipped","sum"),n_raw_nonpositive=("was_nonpositive_raw","sum"))
             .reset_index().sort_values(["candidate","target_month"],kind="stable"))
    if len(monthly)!=720 or monthly.n_portfolios.ne(25).any():
        raise AssertionError("Monthly 25-portfolio grouping failed")
    scores=(monthly.groupby(["candidate","model","alpha"],dropna=False,sort=True)
            .agg(qlike_month_equal=("qlike","mean"),
                 mae_month_equal=("mae","mean"),mse_month_equal=("mse","mean"),
                 n_validation_months=("target_month","size"),
                 n_clipped=("n_clipped","sum"),n_raw_nonpositive=("n_raw_nonpositive","sum"))
            .reset_index().sort_values(["qlike_month_equal","candidate"],kind="stable"))
    scores["n_forecast_rows"] = scores.n_validation_months*25
    scores["clipped_fraction"] = scores.n_clipped/scores.n_forecast_rows
    chosen=[]
    for model in ["HAR_Ridge","Ridge_FullA"]:
        cand=scores.loc[scores.model.eq(model)].sort_values(["qlike_month_equal","alpha"])
        chosen.append({"model":model,"selected_alpha":float(cand.alpha.iloc[0]),
                       "selection_metric":"calendar-month equally weighted 25-portfolio QLIKE",
                       "validation_period":"2012-01 through 2017-12",
                       "n_candidates":len(cand),
                       "selected_candidate":str(cand.candidate.iloc[0]),
                       "selected_validation_qlike":float(cand.qlike_month_equal.iloc[0]),
                       "selected_clip_fraction":float(cand.clipped_fraction.iloc[0])})
    return monthly,scores,pd.DataFrame(chosen)


def run(panel:Path,config_path:Path,out:Path)->dict:
    settings=load_protocol(panel,config_path)
    data=input_data(panel,settings)
    preds,refits=forecast_validation(data,settings)
    monthly,scores,chosen=evaluate_candidates(preds)
    outputs={
        "forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv":preds,
        "tables/LINEAR_VALIDATION_MONTHLY_SCORES.csv":monthly,
        "tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv":scores,
        "tables/LINEAR_SELECTED_PARAMETERS.csv":chosen,
        "audit/LINEAR_ANNUAL_REFIT_LOG.csv":refits,
    }
    hashes={}
    for name,df in outputs.items():
        path=out/name
        path.parent.mkdir(parents=True,exist_ok=True)
        df.to_csv(path,index=False,float_format="%.17g",na_rep="")
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    unique_clipped=int(preds.was_clipped.sum())
    summary={"status":"PASS","stage":"LINEAR","n_models":6,"n_candidate_configurations":10,
             "n_fit_candidates_each_refit":7,"n_annual_training_refits":len(refits),
             "n_validation_months":72,"n_distinct_portfolios":25,
             "n_rows_per_candidate":1800,"n_validation_predictions_total":len(preds),
             "n_clipped_total_across_10_candidates":unique_clipped,
             "prediction_floor":settings["prediction_floor"],
             "selected_har_ridge_alpha":chosen.set_index('model').loc['HAR_Ridge','selected_alpha'],
             "selected_ridge_fulla_alpha":chosen.set_index('model').loc['Ridge_FullA','selected_alpha'],
             "feature_panel_sha256":settings[FEATURE_SHA_KEY],"output_sha256":hashes,
             "source_2018_to_2025_used_for_scoring":False,
             "2026_target_outcomes_loaded_into_model":False,
             "scikit_learn_version":sklearn.__version__,"python":platform.python_version(),
             "notes":"scores are validation, not an independent final test; no B features"}
    q=out/'audit/LINEAR_RUN_SUMMARY.json';q.parent.mkdir(parents=True,exist_ok=True)
    q.write_text(json.dumps(summary,indent=2,default=lambda x: x.item() if hasattr(x,"item") else str(x))+'\n')
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel',type=Path,default=Path('outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'))
    ap.add_argument('--config',type=Path,default=Path('configs/nonlinear/LINEAR_MODEL_CONFIGS.json'))
    ap.add_argument('--out',type=Path,default=Path('outputs/nonlinear'))
    args=ap.parse_args()
    print(json.dumps(run(args.panel,args.config,args.out),indent=2))

if __name__=='__main__':main()
