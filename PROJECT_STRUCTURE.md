# 项目代码结构

项目已按“最终交付优先、历史实验可追溯、原始文件保留”的原则整理。没有删除或覆盖任何已有代码；原始文件仍在原处，整理目录内为可直接使用或归档的副本。

```text
practice1/
├── final_submission_model/       # 唯一建议提交的锁定模型包
├── research_archive/             # 规则、调参与 LightGBM 的学习过程
│   ├── 01_rule_baselines/        # 根目录旧规则与回测脚本副本
│   ├── 02_lgbm_experiments/      # practice2 的全部 LightGBM 实验脚本副本
│   └── 03_legacy_code/           # 当前任务不使用的旧推荐系统与 practice2 压缩快照
├── TRAIN_01_10/                  # 原始训练数据和官方提交模板
├── outputs/                      # 历史运行产物；保留不动
├── reports/                      # 历史回测、诊断和评分产物；保留不动
├── scripts/                      # 原始工作脚本；保留不动，已在归档中分类副本
├── practice2/                    # 原始远端/LightGBM 工作区；保留不动
├── PROJECT_WORKFLOW.md            # 按实际顺序记录的完整建模流程
├── PROJECT_HISTORY.md            # 模型演进、效果与反例
└── TODAY_PROGRESS_2026-08-19.md  # 原始交接记录
```

日常使用时优先进入 `final_submission_model/`。需要理解或复现实验时，从 `research_archive/` 查找相应阶段；需要审计原始上下文时，再查看根目录的原始目录。

`research_archive/03_legacy_code/suggested-order/` 是与本次 11–12 月提交流程没有代码依赖的旧推荐系统副本，保留作参考，不应作为当前模型入口。
