"""Build a 6-model selected validation-only view from the frozen LINEAR candidate output."""
from pathlib import Path
import pandas as pd
import numpy as np


def main():
    p=Path('outputs/nonlinear')
    pred=pd.read_csv(p/'forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv')
    sel=pd.read_csv(p/'tables/LINEAR_SELECTED_PARAMETERS.csv')
    names=['Persistence','Rolling250','EWMA40','HAR_OLS'] + sel.selected_candidate.tolist()
    subset=pred.loc[pred.candidate.isin(names)].sort_values(['candidate','target_month','portfolio_order'],kind='stable')
    assert subset.candidate.nunique()==6 and len(subset)==6*72*25
    subset.to_csv(p/'forecasts/LINEAR_VALIDATION_SELECTED_MODELS.csv',index=False,float_format='%.17g',na_rep='')
    scores=pd.read_csv(p/'tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
    chosen=scores.loc[scores.candidate.isin(names)].sort_values('qlike_month_equal',kind='stable').reset_index(drop=True)
    assert len(chosen)==6
    chosen.to_csv(p/'tables/LINEAR_SELECTED_MODEL_SCORES.csv',index=False,float_format='%.17g',na_rep='')
    month=pd.read_csv(p/'tables/LINEAR_VALIDATION_MONTHLY_SCORES.csv')
    month['clipped_fraction'] = month.n_clipped / month.n_portfolios
    month.loc[:,['candidate','model','alpha','target_month','n_portfolios','n_clipped','n_raw_nonpositive','clipped_fraction']].to_csv(
        p/'audit/LINEAR_CLIPPING_BY_CANDIDATE_MONTH.csv',index=False,float_format='%.17g',na_rep='')
    print(f'Selected model candidates: {names}; 10,800 selected rows, 720 month/candidate clip reports.')

if __name__=='__main__':main()
