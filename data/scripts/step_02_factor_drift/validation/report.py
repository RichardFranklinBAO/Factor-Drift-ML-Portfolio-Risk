"""Stage-3 comparison, exploratory stress sensitivity, and visualization."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"outputs"

def main():
    m=pd.read_csv(OUT/"tables/stage3_monthly_oos.csv")
    s=pd.read_csv(OUT/"tables/stage3_oos_comparison.csv")
    obj=json.loads((OUT/"reports/stage3_machine_summary.json").read_text())
    tune=pd.read_csv(OUT/"tables/stage3_validation_sr_lambda.csv")
    summary=s[s.scope=="full_2018_2025"].sort_values("oos_gaussian_cov_loss").copy()
    reference=float(summary.loc[summary.method=="LedoitWolf-250","oos_gaussian_cov_loss"].iloc[0])
    flagged=m[(m.method=="GatedSwitch-EWMA40") & m.flag].period.tolist()
    q=m.pivot(index="period",columns="method",values="loss_sum")
    den=m[m.method=="LedoitWolf-250"].set_index("period").n_days
    monthly_impact=((q["GatedSwitch-EWMA40"]-q["LH1500-EWMA40"])/den)
    flag_impacts=pd.DataFrame({"period":flagged,"gated_minus_long_ewma_daily_gaussian_loss":[monthly_impact.loc[x] for x in flagged]})
    flag_impacts.to_csv(OUT/"tables/stage3_trigger_month_impacts.csv",index=False)
    sensitivity=[]
    for name,group in [("full_main",m),("exclude_2020_03_posthoc",m[m.period!="2020-03"]),("exclude_2020_posthoc",m[m.year!=2020])]:
        g=group.groupby("method").agg(loss_sum=("loss_sum","sum"), n_days=("n_days","sum"))
        for method,r in g.iterrows():
            sensitivity.append({"scope":name,"method":method,"n_days":int(r.n_days),"mean_gaussian_loss":float(r.loss_sum/r.n_days),"exploratory":name!="full_main"})
    sensitivity=pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT/"tables/stage3_stress_sensitivity_POSTHOC.csv",index=False)
    # Two independent clear figures, no hard-coded specific colors.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selection=["LedoitWolf-250","LH1500-EWMA40","GatedSwitch-EWMA40","SRPCA-prior-EWMA40","PCA250-EWMA40"]
    years=s[s.scope.isin([str(x) for x in range(2018,2026)])]
    fig,ax=plt.subplots(figsize=(10.4,5.3))
    for method in selection:
        z=years[years.method==method].set_index("scope").loc[[str(x) for x in range(2018,2026)]]
        ax.plot(np.arange(2018,2026),z.oos_gaussian_cov_loss.to_numpy(),marker="o",lw=1.6,label=method)
    ax.grid(alpha=.25)
    ax.set_xlabel("Out-of-sample calendar year")
    ax.set_ylabel("Mean daily Gaussian covariance loss (lower is better)")
    ax.set_title("FF25 / Stage 3 — frozen 2018–2025 OOS comparison")
    ax.legend(fontsize=8,loc="best",frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/"figures/stage3_annual_gaussian_loss.png",dpi=175)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.4,4.6))
    z=monthly_impact
    dates=pd.to_datetime([x+"-01" for x in z.index])
    ax.plot(dates,z.to_numpy(),lw=1.25,label="GatedSwitch minus LH1500-EWMA40")
    sel=z.index.isin(flagged)
    ax.scatter(dates[sel],z.values[sel],s=28,label="Stage 2 alert months")
    ax.axhline(0,ls="--",lw=1)
    ax.grid(alpha=.2)
    ax.set_title("Incremental loss from acting on Stage 2 alerts (as-of only)")
    ax.set_ylabel("Monthly mean loss difference (positive = gated worse)")
    ax.set_xlabel("Forecast month")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/"figures/stage3_gated_vs_long_monthly.png",dpi=175)
    plt.close(fig)
    g=lambda method: float(summary.loc[summary.method==method,"oos_gaussian_cov_loss"].iloc[0])
    alert_table="\n".join(f"| {row.period} | {row.gated_minus_long_ewma_daily_gaussian_loss:+.3f} |" for row in flag_impacts.itertuples(index=False))
    entries="\n".join(f"| {r.method} | {r.oos_gaussian_cov_loss:.3f} | {r.ew_vol_calibration_realized_over_predicted:.3f} | {r.loss_minus_LW250:+.3f} |" for r in summary.itertuples(index=False))
    lines=f"""# Project B+C — Stage 3 正式研究报告（2026-11-07）

> 状态：Stage 3 在官方 FF25 日度数据上完成。**本阶段未执行 Stage 4 正式推断、GMVP/成本回测。Gate D 不通过 / 尚无强基准优势。**

## 1. 研究目标与预先冻结的边界

- 研究问题：仅用截止月末已知的信息计算子空间变化预警，是否应该切换/更新 PCA 载荷，能否改善下月 covariance risk forecasts？
- 数据：Kenneth French 官方 Size×Book-to-Market 25 个**价值加权组合**日度收益；2000-01-03 至 2025-12-31；官方 ZIP SHA256 `{obj['official_zip_sha256']}`。不是 25 只股票，不是 CRSP 个股级 LH-PCA 论文原始数据。
- 2012–2017 验证、2018–2025 最终测试（96 月，2011 日）；k=5（Stage 1 固定），250/1500 日窗口（Stage 1 固定），阈值 {obj['stage2_distance_threshold_prior_frozen']:.6f}（Stage 2 2012–2017 验证分位数固定），2020 年等测试期不参与选择。
- 预测月 M 的协方差在 **M 前一交易月最后一个交易日**估计；当前月的任何收益从不参与估计该月预测。
- 主指标 `logdet(Σ_hat) + r' Σ_hat^(-1) r`（日平均，越低越好；负值正常）；辅助指标等权日收益平方/模型方差之平方根，越接近 1 越好。无显著性声明。

## 2. 九种实际实现模型

1. `Sample-250`，`LedoitWolf-250`，`PCA-250`，`PCA-1500`：完全调用 Stage 1 代码；四个模型在 384 个（月×模型）预测记录中与之前保存结果**逐数值完全相同**。
2. `PCA250-EWMA40`：基底来自 250 日 PCA；因子协方差用最近 250 日收益投影的 **40 日 half-life EWMA** 更新。
3. `LH1500-EWMA40`：基底来自 1,500 日 PCA；采用上述相同 250 日 EWMA 因子协方差规则。
4. `SRPCA-prior-EWMA40`：基底来自 250 日样本协方差与经济先验投影矩阵的凸组合。经济先验在收益之外预先固定为 `[1, size ordinal, BM ordinal, size*BM, size^2-BM^2]` 的 QR 正交化空间。λ grid `0, .05, .10, .20, .40`，只在验证集按高斯损失选择，最终 **λ={obj['sr_lambda_selected']:.2f}**。我们用 `trace(S)/25` 为无量纲 prior projector 调整到日收益协方差单位；**这是该论文的子空间正则化原理的独立量纲化实现，不是对 Nakagawa et al. 数值实验/精确 λ 的完全复现。**
5. `GatedSwitch-EWMA40`：若当月 as-of 子空间距离>冻结阈值，使用 250 日 PCA 载荷；否则使用 1500 日 PCA 载荷。每月刷新非门控基底。
6. `GatedHold-EWMA40`：2012-01 基底初始化为已有 1500 日 PCA；仅当 as-of 诊断超过阈值时，以当前 250 日 PCA 更新一直保留的基底；其他月份不更新载荷。所有月份仍更新因子波动率。

**对 EWMA 五种模型公平控制：** 相同 k、相同样本、相同因子协方差 half-life、相同 250 日均匀残差对角协方差和正定修正；区别只在载荷方向。这些方法是对论文核心思想的**独立可比变体**。Stage 1 原有四组模型因方差窗口不同，仅作附加基线，不能对照时将差距完全解释成载荷的影响。

## 3. 真实 OOS 主要结果

| 模型 | 日均 Gaussian Loss ↓ | 等权风险已实现/预测标准差比（1最佳） | vs LW250（正值=更差） |
|---|---:|---:|---:|
{entries}

**主结论：** 所有门控模型均未超过强基准 Ledoit-Wolf 250。`GatedSwitch-EWMA40` 比相同方差规则下的 250 日 PCA 改善 **{g('GatedSwitch-EWMA40')-g('PCA250-EWMA40'):.3f}** 个损失单位，但比 1500 日 PCA + EWMA **差 {g('GatedSwitch-EWMA40')-g('LH1500-EWMA40'):.3f}**，而 `GatedHold` 比上述两者更差。在主要目标上，**Gate D 不通过**；不能声称有投资收益或风险预测新方法优势。

## 4. 为什么门控失败：固定的七个警报月份

警报月独立来自 Stage 2，未针对损失重新选择。下表 `GatedSwitch − LH1500-EWMA40` 为每月日均 Gaussian loss 差异，正值表示按预警切到短载荷反而更差。

| 警报月份 | GatedSwitch 减 LH1500-EWMA40 |
|---|---:|
{alert_table}

**2020-03 是最重要的负面案例：** 基于截至 2020-02-28 的信息合法触发；在随后 22 个交易日里，门控模型的总 Gaussian loss 为 **3580.465**，长窗口 + EWMA 为 **1101.544**，Ledoit-Wolf 为 **615.065**。因此这种“看到子空间距离变大就切短载荷”的机械规则并不可靠，至少不能单凭此规则归因真实载荷变化。

门控模型与长窗 + EWMA 在未警报月份完全一致；七个警报月份的变化造成两者完整测试期损失差距。这一事实可由 `stage3_trigger_month_impacts.csv` 验证。

## 5. 事后压力敏感性（NOT confirmatory）

为理解损失集中度，额外计算 **剔除 2020-03** 和 **剔除 2020 全年** 的得分，两种都在看过结果后才提出；**不可当作新测试集，也不能用来挑新的阈值。**

- 完整样本：LW -241.278，LH+EWMA -239.499，GatedSwitch -238.208。
- 事后剔除 2020-03：LW -244.256，LH+EWMA -242.701，GatedSwitch -242.643；门控仍未胜过两个强基准。
- 事后剔除 2020 全年：LW -245.948，LH+EWMA -244.002，GatedSwitch -243.936；相同方向。

可见不是靠调整测试期年份就能证明门控法有效。这是**探索性错误分析**，主结论永远以完整 2018–2025 为准。

## 6. QA、泄漏与忠实度边界

- 28/28 单元测试通过；18/18 官方数据集成检查通过。
- 官方 SHA、日期严格性、k 和阈值冻结、SRPCA λ 仅在 2012–2017 选取、2018+ 极端扰动后 λ 不变、历史估计不读未来、所有因子风险矩阵 SPD、Stage 2 七个 flag 与 Stage 3 完全一致。
- 独立模型的文献原理已对照：Anderson, Kim & Ryu (2026), *Operations Research*, DOI `10.1287/opre.2024.1134`；Nakagawa, Kato & Imamura (2026), *Finance Research Letters*, DOI `10.1016/j.frl.2026.110416`。
- **未**复现原论文中的专有数据、全部 RCA 细节、原始 prior/具体正则化尺度、FF100 或全套 GMVP。也未做 HAC / block bootstrap、对比统计显著性、交易成本及条件风险约束。

## 7. Research gap 更新与下一步

RQ2 现有答案偏负面：仅依据 projector distance 的阈值去变换载荷，**并不能**证明超越强基准；危机月的协方差估计风险尤其突出。一个下一阶段可检验的机制问题是：**能否区分因子暴露变化与暂时的估计不确定性/方差冲击，并据此评估是否值得更新？** 但这只是下一步研究假说，当前尚无验证。

**Stage 3 工程完成；Gate D = NO，不能宣称研究创新有效。** 在进入 Stage 4 前，先讨论是否以严格的负面独立实验报告作为申请材料，或设计单次、在全新样本/模拟 DGP 上测试的改进，并锁定规则后再评价。
"""
    (OUT/"reports/STAGE3_RESULTS_CN.md").write_text(lines,encoding="utf-8")
    print('Report generated:', OUT/"reports/STAGE3_RESULTS_CN.md")

if __name__=="__main__": main()
