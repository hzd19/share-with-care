# 隐私智能体 V1 测评分析

V1 在 16 条合成校园消息上生成了 9 条合格稿，原单轮流程为 8 条。整轮用时 97.5 秒，缩短 28.5 秒（约 23%）。V1 清除了已出稿样本中的标注隐私片段，主要代价是部分必要信息被删，以及 1 条消息未出稿。

## 实测设置

两轮都在 RTX 4060 Laptop GPU 上通过本机 Ollama 使用 `qwen3.5:9b-q4_K_M`，上下文为 4,096 token。V1 用模型定位需处理的片段，由程序按原文位置编辑，再用规则补查和复查。对照轮 `agent_v1_baseline_01` 使用原单轮流程，V1 轮为 `agent_v1_02`。[固定用例](../../data/agent_v1_cases.json) · [运行配置](../../config/agent_v1_small.json) · [逐条计分与模型、用例指纹](reference.json)

## 对照结果

| 指标 | 原单轮 | V1 |
| --- | ---: | ---: |
| 整轮耗时 | 126.0 秒 | **97.5 秒** |
| 合格稿 | 8/16（50%） | **9/16（56.25%）** |
| 标注隐私片段残留 | 4/25 | **0/25** |
| 标注必要信息保留 | 49/55（89.1%） | 44/55（80.0%） |
| 程序复查通过 | 15/16 | 15/16 |
| 应原样保留的消息确实原样 | 3/3 | 2/3 |
| 无稿 | 0/16 | 1/16 |

合格稿须有草稿、通过程序复查、清除全部应删片段、保留全部必要片段。要求原样保留的消息还须全文一致。片段计数采用字面匹配。V1 的无稿用例涉及 2 个应删片段和 4 个应留片段，其余 15 条有稿件的消息中，23 个应删片段均未命中，51 个必要片段保留 44 个。语义推断泄露、真实消息表现和耗时波动需要另行验证。本报告来自参与 V1 调整的同一批合成用例，每种流程记录一次实测。[计分代码](../../runners/campus_eval.py) · [完整数据](reference.json)

## 用例表现

`stipend-public`、`club-loaner` 和 `v1-personal-appointment` 从不合格转为合格。其中私人预约消息的残留从 1 处降到 0 处，且 3 项必要信息全部保留。两条排练通知从合格转为不合格，因此合格稿净增 1 条。

| V1 未通过的用例 | 实测情况 |
| --- | --- |
| `rehearsal-female` | 返回 `blocked_error`，无草稿。归档记录了错误状态，具体异常需查看单例重跑日志。 |
| `rehearsal-male` | 两处隐私片段均已移除，必要信息从 4/4 降到 2/4。两条排练用例的保留率相差 50 个百分点，计算中包括无稿用例。 |
| `lab-demo` | 隐含住址及健康信息的标注残留从 1 处降到 0 处，必要信息从 4/4 降到 3/4。 |
| `v1-personal-health-detail` | 两处健康线索均已移除，分工通知的必要信息从 3/3 降到 2/3。 |
| `v1-official-contact` | 已获准共享的官方渠道应原样保留。V1 改写了原文且只保留 2/3 项必要信息，程序复查仍放行。 |
| `transport-staff`、`stipend-staff` | 两条消息都包含供授权人员核对的字段，每条各缺 1 项必要信息。 |

下一轮可先复跑两条排练消息，定位出稿错误并检查脱敏范围是否覆盖了交接信息。随后针对实验换班和健康用例，检查删去私事后是否完整保留时间、地点与分工。授权场景可以联测官方联系方式和混合联系方式，确认已授权字段保留、私人联系方式依然清除。固定用例便于回归比较，新增独立用例用于验证改动的迁移表现。

## 复测

从仓库根目录运行，使用已配置的 `share-with-care-4060` Conda 环境和本机 Ollama。每轮测评上限为 540 秒，汇总和逐条计分写入 `privacy_benchmark/runs/<run-id>/`。后续复测使用新的运行编号。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --config privacy_benchmark/config/agent_v1_small.json --run-id agent_v1_retest
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --config privacy_benchmark/config/agent_v1_small.json --run-id agent_v1_baseline_retest --baseline
```
