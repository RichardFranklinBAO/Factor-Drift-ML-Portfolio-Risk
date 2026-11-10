"""Independent LINEAR CSV arithmetic audit; does not fit ML or access 2018+ outcomes."""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def audit(directory:Path)->dict:
    predictions=pd.read_csv(directory/'forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv')
    monthly=pd.read_csv(directory/'tables/LINEAR_VALIDATION_MONTHLY_SCORES.csv')
    candidates=pd.read_csv(directory/'tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
    selected=pd.read_csv(directory/'tables/LINEAR_SELECTED_PARAMETERS.csv')
    logs=pd.read_csv(directory/'audit/LINEAR_ANNUAL_REFIT_LOG.csv')
    assert len(predictions)==18000 and predictions.candidate.nunique()==10
    assert predictions.target_month.min()=='2012-01' and predictions.target_month.max()=='2017-12'
    assert len(monthly)==720 and len(candidates)==10 and len(logs)==42
    checks=[]
    for candidate,g in predictions.groupby('candidate'):
        fc=g.prediction_variance.to_numpy(float)
        obs=g.target_variance.to_numpy(float)
        exact=np.log(fc)+obs/fc
        assert np.isfinite(exact).all()
        assert not (fc<1e-10).any()
        assert np.max(np.abs(exact-g.qlike.to_numpy(float)))<1e-9
        assert np.max(np.abs(np.abs(obs-fc)-g.absolute_error.to_numpy(float)))<1e-12
        mm=pd.DataFrame({'m':g.target_month.values,'q':exact,'ae':abs(obs-fc),'se':(obs-fc)**2}).groupby('m').mean()
        c=candidates.loc[candidates.candidate.eq(candidate)].iloc[0]
        assert len(mm)==72
        assert np.isclose(mm.q.mean(),c.qlike_month_equal,atol=1e-10)
        assert np.isclose(mm.ae.mean(),c.mae_month_equal,atol=1e-12)
        assert np.isclose(mm.se.mean(),c.mse_month_equal,atol=1e-12)
        assert sum(g.was_clipped)==int(c.n_clipped)
        checks.append({'candidate':candidate,'qlike':float(mm.q.mean()),'n_months':len(mm),'n_rows':len(g),'clipped':int(g.was_clipped.sum())})
    for m in ('HAR_Ridge','Ridge_FullA'):
        c=candidates.loc[candidates.model.eq(m)].sort_values(['qlike_month_equal','alpha'])
        actual=selected.loc[selected.model.eq(m)].iloc[0]
        assert float(actual.selected_alpha)==float(c.alpha.iloc[0])
        assert len(c)==3
    assert sorted(logs.fit_at_january.unique().tolist())==[f'{y}-01' for y in range(2012,2018)]
    for y,fr in logs.groupby('fit_at_january'):
        yy=int(y[:4]); assert len(fr)==7
        assert fr.n_training_months.eq(144+12*(yy-2012)).all()
        assert fr.n_training_portfolio_month_rows.eq(25*(144+12*(yy-2012))).all()
        assert (fr.max_training_label_available_at<=f'{yy-1}-12-31').all()
    return {'status':'PASS','audit_scope':'validation-period csv arithmetic and annual-fit metadata',
            'n_candidates':len(checks),'n_scored_rows':len(predictions),'validation_months':72,
            'selected':{r['model']:r['selected_alpha'] for _,r in selected.iterrows()},
            'details':checks,'no_2018_2025_scoring':bool((predictions.target_month<'2018-01').all()),
            'output_source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                    (directory/'forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv',directory/'tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')}}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/nonlinear',type=Path)
    parser.add_argument('--result',default='outputs/nonlinear/audit/LINEAR_INDEPENDENT_SCORE_AUDIT.json',type=Path)
    args=parser.parse_args()
    data=audit(args.out)
    args.result.parent.mkdir(parents=True,exist_ok=True)
    args.result.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({k:v for k,v in data.items() if k!='details'},indent=2))

if __name__=='__main__':main()
