# 规则模型

规则模型是确定性的排序公式，而非 LightGBM 的二进制/文本树模型；因此它们以“版本参数 + 实现入口”的方式保存。两个 JSON 均记录了锁定提交实际使用的规则分量及其融合权重。

| 文件 | 预测月份 | 规则在最终排名中的权重 | 可执行实现 |
|---|---|---:|---|
| `november_near_rule_w0p7.json` | 11 月（近端） | 0.7 | `../scripts/run_lgbm_near_horizon.py` |
| `december_far_rule_w0p4.json` | 12 月（远端） | 0.4 | `../scripts/time_decay_model.py` + `../scripts/run_strict_lgbm_rule_blend.py` |

LightGBM 的权重分别为 0.3 和 0.6。融合发生在候选 SKU 的**排名得分**层，而不是直接混合两个原始分数；这避免了不同模型原始分数尺度不一致的问题。

11 月 `november_near_rule_w0p7.json` 只描述规则分的固定公式。近端 LightGBM 的 39 个候选特征位于 `../MODEL_TRAINING_AND_FEATURES.md`，不应误当作规则模型本身的输入清单。
