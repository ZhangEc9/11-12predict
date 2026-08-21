# 最终提交模型（锁定版本）

本目录是当前唯一建议提交的模型包，已从 `practice2` 提取并与历史实验隔离。它保留了确切的月度预测、训练代码、LightGBM 模型文件、参数和验证报告；不依赖 `practice2` 的运行路径。

## 锁定方案

| 预测月份 | 锁定输出 | 方法 |
|---|---|---|
| 2025-11 | `monthly_predictions/submission_november_rule_w0p7_lgbm.csv` | 近端新规则 0.7 + LightGBM 0.3，Top-8（冷启动 Top-5） |
| 2025-12 | `monthly_predictions/submission_december_far_rule_w0p4_lgbm.csv` | 远端规则 0.4 + LightGBM 0.6 的排名融合，Top-8（冷启动 Top-5） |

合并后的提交文件是 `outputs/submission_final.csv`。它与根目录原有的 `outputs/submission_h1near_w0p7_h2_w0p4.csv` 内容对应。

## 使用

在项目根目录执行：

```powershell
D:\Anaconda\python.exe .\final_submission_model\assemble_submission.py
```

该命令只校验并按官方模板排序合并两个月的锁定 CSV，不会重新训练模型。运行后会覆盖本目录的 `outputs/submission_final.csv`，这是该目录中唯一设计为提交的文件。

## 目录说明

```text
final_submission_model/
├── assemble_submission.py       # 锁定月度结果的安全合并入口
├── monthly_predictions/         # 11 月、12 月的精确输入预测
├── models/                      # 近端 / 远端已训练 LightGBM 文本模型
├── rule_models/                 # 11 月、12 月规则模型的锁定参数与实现入口
├── scripts/                     # 可复现训练与生成代码
├── config/                      # 远端规则参数
├── reports/                     # 选择依据和已知限制
└── outputs/submission_final.csv # 最终提交文件
```

完整的训练窗口、规则输入、LightGBM 特征与已保存模型的特征重要性见 `MODEL_TRAINING_AND_FEATURES.md`。

## GitHub 复现

仓库同时保存了锁定的两个月预测 CSV、两棵 LightGBM 文本模型和一份最小
原数据包。快速复现最终提交文件：

```powershell
D:\Anaconda\python.exe .\reproduce_frozen.py
```

该命令会校验锁定文件并重新合并出
`final_submission_model/outputs/submission_final.csv`。如果要从订单重新训练，
先运行 `D:\Anaconda\python.exe .\scripts\clean_orders.py`，再按本 README 中的近端/远端脚本执行；
训练会明显慢于快速复现路径。

重新训练时，`scripts/run_h1_lgbm_near_horizon.py` 对应 11 月；12 月的 0.4 融合由 `scripts/run_strict_lgbm_rule_blend.py` 和 `scripts/generate_experimental_lgbm_rule_blends.py` 组成。它们读取项目根目录的 `TRAIN_01_10/`，且近端脚本还使用已生成的 `outputs/returns_orders.csv`。

快速筛选 12 月远端 LGBM 新特征时，运行 `scripts/run_h2_lgbm_feature_screen.py`。它只回测 `2025-08-31 → 2025-10`，冻结现有远端规则，比较当前 `R0×0.4 + L0×0.6`、L1 单独和 `R0+L1` 权重网格；不会生成或替换最终 12 月提交文件。

## 已知限制

11 月 0.7 融合在两段严格近端回测中被选中。12 月以 **cutoff 等权平均宏 F1** 作为选择口径：0.4 融合为 **0.323125**，高于纯 LightGBM 的 **0.320628**，因此被选为远端模型。它在 9 月窗口低 `0.001684`、在 10 月窗口高 `0.006678`；这说明提升来自有限的两个窗口，稳定性仍应持续观察，但不构成排除该模型的理由。原始报告的“双窗口均胜出”是旧的过严门槛，保留在 `reports/strict_lgbm_rule_rank_blend.json` 作历史记录；当前决策详见 `reports/MODEL_SELECTION.md`。
