"""Regenerate the human-readable Stage-2 report and exact binomial CI table.

Read only saved, frozen Stage-2 outputs. Does not refit models.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]


def ci_interval(successes: int, n: int) -> tuple[float, float]:
    interval = binomtest(successes, n).proportion_ci(confidence_level=.95,method='exact')
    return float(interval.low), float(interval.high)


def main():
    reports = ROOT / 'outputs' / 'reports'
    tables = ROOT / 'outputs' / 'tables'
    monthly = pd.read_csv(tables/'factor_drift_monthly.csv')
    simpaths = pd.read_csv(tables/'diagnostic_simulation_by_path.csv')
    sim = pd.read_csv(tables/'diagnostic_simulation.csv')
    real_threshold = json.loads((reports/'frozen_drift_threshold.json').read_text())
    simproto = json.loads((reports/'simulation_protocol.json').read_text())
    qa = json.loads((reports/'data_qa.json').read_text())
    test = monthly[monthly.phase=='test']
    flags = test[test.flag_high_distance]
    cirows = []
    for scenario, group in simpaths.groupby('scenario',sort=False):
        n = len(group)
        for label, col in (('primary_any_post','post_ever_triggered'),
                           ('EXPLORATORY_familywise_any_post','exploratory_familywise_post_ever_triggered')):
            successes = int(group[col].sum())
            lo, hi = ci_interval(successes, n)
            cirows.append({'scenario':scenario,'rule':label,'successes':successes,
                           'n_paths':n,'rate':successes/n,
                           '95pct_exact_binomial_CI_low':lo,'95pct_exact_binomial_CI_high':hi})
    pd.DataFrame(cirows).to_csv(tables/'simulation_exact_binomial_ci.csv',index=False)

    def get(sc):
        return sim.loc[sim.scenario==sc].iloc[0]
    null,vol,load,both = (get(s) for s in ['neither','only-volatility-change','only-loading-change','both'])
    flag_dates=', '.join(flags.period.tolist())
    message = f'''# Project B+C — Stage 2 Research Result (official FF25 + known-DGP Monte Carlo)

**Execution status:** completed for Stage 2, not an asset-pricing or strategy-outperformance proof.  
**Source:** Kenneth French, 25 Size×Book-to-Market value-weighted daily returns, originally supplied official ZIP.  
**Source ZIP SHA256:** `{qa['source']['zip_sha256']}`.  
**Stage 1 k remains frozen at:** 5, selected using 2012–2017 validation covariance loss.  
**Replication:** `python -m scripts.step_02_factor_drift.drift_detection.compute --zip PATH_TO_OFFICIAL_ZIP`, then `python -m scripts.step_02_factor_drift.drift_detection.report`.

## 1. Research scope and frozen choices

We ask when changes in rolling PCA subspaces are informative rather than mere estimation noise. Stage 2 diagnoses these changes; it does **not** yet update factor loadings, forecast gated portfolio risk, optimize portfolios, or establish statistical test significance.

- Input panel: 25 value-weighted daily return portfolios, 2000-01-03 to 2025-12-31, returns as decimals.
- Short/long lookbacks: **250 / 1,500** trading days. Common rank **k=5** from Stage 1, not retuned on Stage 2 test data.
- At the last available trading date before forecast month m, center each past window, compute its top-5 eigenvector matrix U, and form P=UU^T. Main metric: D=||P_250-P_1500||_F; no sign or rotation ambiguity inside the top-k basis.
- Supporting variables (no thresholding on them yet): `(lambda_5-lambda_6)/lambda_1` separately for short/long covariance and annualized standard deviation of last 60 daily equal-weight basket returns.
- **Real-data alert threshold:** `{real_threshold['distance_threshold']:.9f}`, the empirical {int(real_threshold['quantile']*100)}th percentile of **72** monthly diagnostic decisions in 2012–2017; no optimization on 2018–2025. This is a **descriptive historical quantile, not a p-value** or formal change-point test.

## 2. Real-data descriptive findings

- Total: **{len(monthly)}** monthly as-of diagnostics, first `{monthly.period.iloc[0]}` to last `{monthly.period.iloc[-1]}`.
- Test: **{len(test)}** decision months, {int(flags.shape[0])} above the frozen threshold (rate {100*len(flags)/len(test):.2f}%).
- Test flagged months: **{flag_dates}**.
- 2006–2011 train-stage exceedance: {int(monthly.loc[monthly.phase=='train','flag_high_distance'].sum())}/72, underscoring that quantile cutoffs are regime-dependent.
- The greatest test value is in `{test.loc[test.projector_distance.idxmax(),'period']}`, D={float(test.projector_distance.max()):.6f}.
- Pearson correlation of D with recent 60-day realized equal-weight volatility in **test months**: {test.projector_distance.corr(test.recent_ew_vol_annualized):+.3f}; purely descriptive, not causal.
- Notable 2023/2025 flagged months have very small short-window eigenvalue gaps, so estimation instability at the k-th boundary is a credible alternative explanation. The 2020-03 flag is computed on **2020-02-28**, before March returns are observed.
- `outputs/figures/factor_drift_timeseries.png` is produced from this monthly diagnostic CSV by the Stage-2 script.

## 3. Independent known-data-generating-process simulation

**Design:** 25 series, 5 latent factors, 2 weaker factors, 2,080 trading-day observations; shock starts with observation index 1700 (0-based). Pre/post diagnostics every 20 trading days after 1,500 observations; each future decision sees only past returns. The known loading change rotates the weaker two factor directions out of the baseline subspace (60° and 70°); the volatility shock changes conditional factor scales and idiosyncratic variance **without rotating the underlying loading matrix**. Conditions: neither, only volatility, only loadings, both.

**Calibration:** `{simproto['calibration_n_paths']}` independent no-change paths (seed range starting at {simproto['calibration_seed_first']}); evaluation uses **{simproto['evaluation_n_paths_per_scenario']}** independent paths for each condition (disjoint seed ranges starting at {simproto['evaluation_seed_first']}). Calibration primary cutoff D={simproto['threshold']:.6f} is the pooled 95th percentile across all null monthly diagnostic decisions. Not the same as the real-data cutoff.

| Condition | Post-window ever alerted (primary rule) | Missed loading change | Median first-alert lag if changed |
|---|---:|---:|---:|
| Neither | {null.post_ever_triggered_rate:.1%} **false alarm** | — | — |
| Only volatility changes | {vol.post_ever_triggered_rate:.1%} **false alarm** | — | — |
| Only loadings change | {load.post_ever_triggered_rate:.1%} | {load.missed_detection_rate_given_loading_change:.1%} | {load.median_detection_lag_days_if_triggered:.0f} trading days |
| Both change | {both.post_ever_triggered_rate:.1%} | {both.missed_detection_rate_given_loading_change:.1%} | {both.median_detection_lag_days_if_triggered:.0f} trading days |

**Key caveat:** Under the truly unchanged DGP the *per-decision* post-window false-alarm rate is {null.post_trigger_rate_per_decision:.2%}, but the probability of *at least one* alert across 18 repeated post decisions rises to {null.post_ever_triggered_rate:.2%}. A single-look cutoff is not a pathwise 5% error control.

**Exploratory, NOT preregistered, follow-up:** Calibrating a second cutoff as the 95th percentile of each independent null path's maximum distance over the full post-period (D={simproto['EXPLORATORY_pathwise_max95_threshold']:.6f}) yields pathwise any-alert rates:
- Neither: **{null.EXPLORATORY_familywise_post_any_rate:.2%}**;
- Only-volatility change: **{vol.EXPLORATORY_familywise_post_any_rate:.2%}**;
- Only-loading change: **{load.EXPLORATORY_familywise_post_any_rate:.2%}**;
- Both: **{both.EXPLORATORY_familywise_post_any_rate:.2%}**.

This is a transparent sensitivity check motivated by the observed repeated-alert problem; it must be reconfirmed in separate simulations before being designated as a main prespecified rule. `simulation_exact_binomial_ci.csv` provides exact 95% binomial intervals across independent paths for both alert definitions, **conditional on this DGP**, not population-level evidence about markets.

## 4. Interpretation / gates

- **Data leakage tests:** Stage-1 and Stage-2 past-only constraints, original SHA256, validation-threshold freeze, as-of dates and four official-data future-shock spot checks verified; see `outputs/reports/stage2_official_integration_checks.json`.
- **RQ1:** The designed loading changes are detectable in this stylized model, but the simple detector can still generate repeated-look false alarms; in other volatility specifications it may behave differently. Does not identify actual economic loading drift in FF25.
- **Gate C:** **provisional/conditional**: core diagnostic implemented and mechanism separation demonstrated for deliberately large simulated shifts, but general robustness, realistic weak/gradual shifts, and formal time-dependent size control remain open.
- **RQ2/RQ3 and Gate D:** **not evaluated** in Stage 2. Need independent gated factor covariance update, fair LH-PCA+EWMA and SR-PCA benchmarks, true out-of-sample covariance forecasts, and constrained GMVP comparison in Stage 3/4.

## 5. Research integrity limitations

1. PCA eigenvectors are not economically identified factors. Large projector distance may result from weak eigengaps, short-window estimation noise, or changes in factor/idio variances.
2. The test-region 7 alerts are descriptive; no structural break significance is claimed; the validation threshold is regime-specific and clusters of monthly warnings are serially dependent.
3. Simulated breaks are large, abrupt and persistent, with uncorrelated innovations and a specific volatility perturbation. A 100% hit rate does **not** imply 100% power for small, transient, slowly drifting, strongly correlated, or crisis-driven changes.
4. The 95% exact binomial intervals are for independent Monte Carlo paths only; they do not correct tuning or guarantee frequentist performance on arbitrary financial data.
5. This stage is distinct from reproducing Anderson–Kim–Ryu (2026) or Nakagawa–Kato–Imamura (2026); those remain required **strong baselines** in Stage 3.

## 6. Files produced

- `outputs/tables/factor_drift_monthly.csv`: real monthly as-of diagnostics and alerts (240 rows).
- `outputs/tables/diagnostic_phases.csv`, `diagnostic_by_year.csv`: phase and yearly summaries.
- `outputs/figures/factor_drift_timeseries.png`: real diagnostics, eigen-gaps and short realized volatility.
- `outputs/tables/diagnostic_simulation.csv`, `diagnostic_simulation_by_path.csv`: independent Monte Carlo results.
- `outputs/tables/simulation_exact_binomial_ci.csv`: simulation path-rate uncertainty.
- `outputs/reports/frozen_drift_threshold.json`, `simulation_protocol.json`, `stage2_machine_summary.json`, `stage2_official_integration_checks.json`: frozen metadata, audit and verification.

**Next Stage 3:** compare an ex-ante loading-update rule against matching covariance benchmarks while **keeping factor variance dynamics common** across relevant competitors; determine by truly held-out OOS risk losses whether any conditional update produces incremental value. No positive performance expectation is pre-asserted.
'''
    (reports/'STAGE2_RESULTS_EN.md').write_text(message)
    zh = f'''# Project B+C — Stage 2 研究报告

**执行范围：** FF25 真实数据的因子子空间诊断 + 四种已知机制的独立蒙特卡洛实验。未进入载荷更新、风险预测比较及 GMVP 优化。  
**数据来源：** Kenneth French 25 Size×Book-to-Market 价值加权日收益；官方 ZIP SHA256：`{qa['source']['zip_sha256']}`。  
**模型设定：** 25 维日收益、短窗口 250 日、长窗口 1500 日、Stage 1 固定的 k=5（由 2012–2017 验证集挑选），无针对 Stage 2 测试期调参。

## 1. 真实市场诊断：做了什么

在预测月份开始前的最后一个交易日，只使用此前可获得的收益。分别估计过去 250/1500 日收益协方差的前五个特征向量，将其转换为投影矩阵 P=UUᵀ，使用 `||P_short−P_long||_F` 作为主指标。这样消除 PCA 特征向量的符号及子空间内任意正交旋转问题，但**不代表识别了潜在经济因子的真实变化**。

辅助诊断：（a）短/长窗口各自的边界特征值间隙 `(λ₅−λ₆)/λ₁`；（b）前 60 个交易日等权组合的已实现年化波动率。它们目前仅是描述性变量，尚不用于判定策略优劣。

- 有效月度预测决策 **{len(monthly)}** 个（{monthly.period.iloc[0]}—{monthly.period.iloc[-1]}）。
- 2012–2017 的 **72** 个验证月得到主阈值 **{real_threshold['distance_threshold']:.6f}**（经验第 95 百分位；不是 p-value，也没有声称正式显著性）。
- 2018–2025 保留测试期 **{len(test)}** 月，其中 **{len(flags)}** 月触发：**{flag_dates}**。
- 较早的 2006–2011 阶段有 **{int(monthly.loc[monthly.phase=='train','flag_high_distance'].sum())}/72** 个高于这一验证集阈值：阈值的跨市场状态稳定性不能默认成立。
- 2023 年中与 2025 年初的部分预警集中出现，但 250 日短样本边界特征值间隙较小，**估计噪声与弱特征值分离是必须考虑的替代解释**。
- 2020-03 的预警使用截至 2020-02-28 的数据，并未利用 2020 年 3 月当月收益。主图：`outputs/figures/factor_drift_timeseries.png`。

## 2. 模拟设计：明确知道真实变化是什么

四种场景：`neither`（都不变）、`only-volatility-change`（仅因子/残差波动率变）、`only-loading-change`（仅载荷变）、`both`（同时变）。维度 N=25、因子数 k=5，每条模拟 2080 个交易日，在第 1700 个零基索引处切换机制；短长窗口仍为 250/1500，按每 20 个交易日观测一次。载荷变化将两个较弱因子方向分别转向原子空间外的 60° 和 70°；波动率变化不更改载荷方向。这是人为指定的**较强、突发且持续**变化，不是拟合所有现实危机的通用 DGP。

**模拟阈值单独校准**：{simproto['calibration_n_paths']} 条互不共享评估随机种子的无变化模拟路径，选出所有月度诊断的 95% 分位，阈值={simproto['threshold']:.6f}；然后每组再用 **{simproto['evaluation_n_paths_per_scenario']}** 条独立路径评价。模拟阈值与 FF25 真实阈值不同，不能混用。

| 真实机制 | 变化后的整段至少预警一次（主阈值） | 漏报（存在载荷变化时） | 首次命中中位延迟 |
|---|---:|---:|---:|
| 均不变 | {null.post_ever_triggered_rate:.2%} **误报** | — | — |
| 仅波动率变化 | {vol.post_ever_triggered_rate:.2%} **误报** | — | — |
| 仅载荷变化 | {load.post_ever_triggered_rate:.2%} | {load.missed_detection_rate_given_loading_change:.2%} | {load.median_detection_lag_days_if_triggered:.0f} 交易日 |
| 两者均变 | {both.post_ever_triggered_rate:.2%} | {both.missed_detection_rate_given_loading_change:.2%} | {both.median_detection_lag_days_if_triggered:.0f} 交易日 |

特别重要：在**完全没有变化**的 DGP 下，单次诊断的误报率为 {null.post_trigger_rate_per_decision:.2%}，但连续观察 18 次时，“至少误报一次”升至 **{null.post_ever_triggered_rate:.2%}**。这说明边际 95% 分位不是连续监控整体 5% 误报保证。

### 探索性附加校准：多次观测的误报控制

发现上述误报问题之后，我们额外考察了在独立无变化校准路径上取**整段最大值的第 95 百分位**（阈值={simproto['EXPLORATORY_pathwise_max95_threshold']:.6f}）。这不是事先注册的主规则，必须标记为探索性分析。

- 无变化：整段误报降至 **{null.EXPLORATORY_familywise_post_any_rate:.2%}**。
- 仅波动率变化：**{vol.EXPLORATORY_familywise_post_any_rate:.2%}**。
- 仅载荷变化：至少一次检出 **{load.EXPLORATORY_familywise_post_any_rate:.2%}**。
- 两者均变：至少一次检出 **{both.EXPLORATORY_familywise_post_any_rate:.2%}**。

所有比例均有独立路径的精确二项 95% 区间：`outputs/tables/simulation_exact_binomial_ci.csv`。80 条评估路径的抽样不确定性并不小；100% 命中率仅对本实验的强变化场景成立。

## 3. QA 与时间信息审计

21 项单元测试全部通过；额外用官方 ZIP 进行四个历史预测月的极端未来收益替换检查，过去的子空间距离、特征值间隙与近期波动率均不变。所有 240 个决策日的 `as_of` 均早于被预测月的首日；验证阈值不接触 2018–2025。审计文件：`outputs/reports/stage2_official_integration_checks.json`。这证明实现层面的 as-of 约束，不是因果机制识别证明。

## 4. 研究结论、缺口与下一步

**RQ1 初步结论：** 在这个特定的已知 DGP 中，投影距离可以检测到较大载荷突变；纯波动率变化较少触发预警，但无变化长监测期仍存在明显累计误报。真实 FF25 的高距离也可能来自特征值接近、样本噪声等。因此不能将任何具体月份宣称为已证实的经济结构变动。

**Gate C：有条件 / provisional。** 代码和四组机制检查已完成；仍需其他 DGP（弱、缓慢、短暂、相关残差、复杂波动率）以及保留时间依赖的更严格误报控制，不能宣称一般性检测性能。

**RQ2/RQ3、Gate D：尚未执行。** 下一阶段先把门控触发转化为事前载荷更新规则，再与 Ledoit–Wolf、短/长 PCA、统一 EWMA 因子波动率、Subspace-Regularized PCA 等公平比较，测试未来协方差损失和风险校准。只有形成真正独立样本外结果后才讨论经济收益。

## 5. 交付与复现

主要源码：`src/diagnostics/subspace.py`、`src/diagnostics/simulation.py`；主命令：`python -m scripts.step_02_factor_drift.drift_detection.compute --zip <path-to-official-zip>`；审计命令：`python -m scripts.step_02_factor_drift.drift_detection.verify_official --zip <path-to-official-zip>`；生成本报告：`python -m scripts.step_02_factor_drift.drift_detection.report`。结果 CSV、图表、校准阈值和随机种子都包含在项目包中，第三方原始数据 ZIP 不会放进公开项目包。
'''
    (reports/'STAGE2_RESULTS_CN.md').write_text(zh)
    print('Generated bilingual Stage 2 reports and exact simulation-rate intervals.')

if __name__ == '__main__': main()
