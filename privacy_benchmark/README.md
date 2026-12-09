# 隐私测评归档

归档覆盖校园脱敏回归，以及 PII-Bench-ZH Chat 和 RedacBench 的模型测评。下载 [测评报告](report.html) 后可用浏览器直接打开，查看版本对照、历史汇总和样本级评分。

| 位置 | 内容 |
| --- | --- |
| [V1 分析](baselines/agent_v1/README.md) · [V2 分析](baselines/agent_v2/README.md) | 同一批 16 条合成校园消息的版本对照、计分说明和逐条指标 |
| [V2 全量断点](baselines/agent_v2/full_run_checkpoint.json) | 已实测 46/3,499 条，包含运行指纹和逐条指标 |
| [历史基线](baselines/) | Qwen3.5、GLM-4、Ministral 在两个数据集上实测 10,347/10,497 条，另附试跑和校园场景汇总 |
| [config/](config/) | 运行配置与从 Qwen3.5 历史测评提取的初版提示词 |
| [data/](data/) | 固定校园用例、历史试跑排除的样本编号和数据指纹 |
| [runners/](runners/) | 全量评测、校园应用评测和原先的试跑脚本 |
| [tests/](tests/) | 网页、隐私引擎、飞书交付和测评脚本的回归测试 |
| `runs/` | 本地评测的配置、逐条结果和汇总，按运行编号保存 |

## 运行

在仓库根目录的 PowerShell 执行。数据检查只读本地文件。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --check-only --per-dataset 0
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --check-only
conda run -n share-with-care-4060 python -m pytest -q privacy_benchmark/tests
```

### V2 智能体小测评

V2 沿用 V1 的 16 条合成用例、模型和计分口径。整轮运行上限为 540 秒，输出仍包含汇总和逐条指标。[V2 配置](config/agent_v2_small.json) · [V2 与 V1 对照](baselines/agent_v2/README.md)

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --config privacy_benchmark/config/agent_v2_small.json --run-id agent_v2_retest
```

### V2 公开数据集全量测评

计划包括 PII-Bench-ZH Chat 的 2,995 条和 RedacBench 的 504 条。V2 使用本地 Qwen3.5 9B Q4_K_M 和 4,096 token 上下文。当前断点只覆盖 PII-Bench-ZH Chat 的前 46 条，其中 25 条出稿且通过程序复查，6 条稿件仍有字面隐私残留。按出稿样本的标注计，残留为 6/63 处。合成校园用例的合格率仅适用于那 16 条固定用例。

本地数据备齐后可以先校验样本计划。需要从头运行时使用新编号。拥有原 `agent_v2_full_01` 本地结果的环境可以从第 47 条继续。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --config privacy_benchmark/config/agent_v2_full.json --check-only
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --config privacy_benchmark/config/agent_v2_full.json --run-id agent_v2_full_02
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --config privacy_benchmark/config/agent_v2_full.json --run-id agent_v2_full_01 --resume
```

### V1 智能体小测评

[V1 用例](data/agent_v1_cases.json) 固定 16 条合成校园消息，覆盖直接标识、健康与行程等隐私、授权保留以及正常内容原样通过。配置和参考数据使用同一模型及用例集。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --config privacy_benchmark/config/agent_v1_small.json --run-id agent_v1_next
```

同样配置加 `--baseline` 可测原单轮流程。每轮上限 540 秒，输出汇总和逐条计分。逐条指标包括复查是否放行、标注片段的残留、必要信息保留和耗时。合格稿需要通过复查，满足应删与应留标注，并按用例要求保留正常原文。

初版在 RTX 4060 Laptop 上使用同一份 Qwen3.5 9B Q4_K_M 和 4,096 token 上下文。逐条表现、失分原因和复测方法见 [V1 测评分析](baselines/agent_v1/README.md) 与 [V1 参考数据](baselines/agent_v1/reference.json)。

| 16 条用例 | 原单轮 | V1 |
| --- | ---: | ---: |
| 整轮实测耗时 | 126.0 秒 | 97.5 秒 |
| 合格稿 | 8/16 | 9/16 |
| 标注隐私片段仍残留 | 4/25 | 0/25 |
| 标注必要信息保留 | 49/55 | 44/55 |
| 无稿件 | 0 | 1 |

这些计数依据固定用例的字面标注和程序复查状态。原样保留的要求同时检查草稿全文。

### 直接模型测评与历史对照

直接测评使用本机 Ollama 和当前部署所用的 4,096 token 上下文。默认每套抽 5 条，固定种子为 42，并排除旧试跑用过的原文及重复项。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --run-id v1_quick
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --run-id v1_single
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --run-id v1_staged --staged
```

修改后用新的 `--run-id`。可复制 JSON 配置并用 `--config` 指定变体，也可在配置里指向不同的提示词文件。配置内部的数据和提示词路径相对于本测评目录。直接测评输出 `run_config.json`、`results.jsonl` 和 `summary.json`，并记录选中样本的 SHA-256。只有续跑同一次直接测评时才用原编号加 `--resume`。

旧命令 `python eval/run_benchmark.py` 仍可调用同一套校园测评。省略 `--output` 时，汇总写入 `runs/campus_时间戳/`。

历史全量基线使用 8,192 token 上下文。排除试跑及重复项后，每个模型在归档的两个数据集上计划测 3,499 条。按此口径复跑时设 `num_ctx` 为 8192，设 `per_dataset` 为 0，并选择相应模型。Ministral 在 RedacBench 第 354 条遇到 HTTP 500，保留该条请求失败记录。校园用例的实际推理依赖仓库当前能导入的 `core`。

| 历史全量基线 | PII-Bench-ZH Chat 实测 | RedacBench 实测 | 合计实测 |
| --- | ---: | ---: | ---: |
| [Qwen3.5](baselines/qwen35_full/summary.json) | 2,995/2,995 | 504/504 | 3,499/3,499 |
| [GLM-4](baselines/glm4_full/summary.json) | 2,995/2,995 | 504/504 | 3,499/3,499 |
| [Ministral](baselines/ministral_full/summary.json) | 2,995/2,995 | 354/504 | 3,349/3,499 |

实测数包含无效输出和请求失败。网页单列输出有效率、隐私检出和清除指标。字面残留率按可匹配的标注片段计算，RedacBench 的命题标注无对应字面分数。

在其他机器复现直接测评时，按 [数据清单](data/manifest.json) 将 `data_pii_bench_zh_chat.txt` 和 `dataset.txt` 放到本目录的 `data/raw/`，核对 SHA-256。[试跑排除清单](data/historical_excluded_cases.json) 随仓库提供。原始数据、含原文的逐条结果和新运行结果存放在 Git 忽略的位置，报告与断点只发布样本编号和评分。
