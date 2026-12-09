# 隐私测评初版

目录里有三套原始数据的模型测评，以及使用仓库当前代码的校园脱敏回归。两个入口都使用现有的 `share-with-care-4060` Conda 环境。

| 位置 | 内容 |
| --- | --- |
| [config/](config/) | 运行配置与从 Qwen3.5 历史测评提取的初版提示词 |
| [data/](data/) | 三套原始输入、10 条校园用例、原仓库的 PII-Bench-ZH、PrivacyLens 和 TAB 补充语料，以及数据的 SHA-256 清单 |
| [runners/](runners/) | 全量评测、校园应用评测和原先的试跑脚本 |
| [baselines/](baselines/) | Qwen3.5、GLM-4、Ministral 的历史配置和结果、试跑结果，以及应用单轮与分阶段的汇总 |
| [tests/](tests/) | 网页、隐私引擎、飞书交付和测评脚本的回归测试 |
| `runs/` | 每次新运行的配置和结果，按编号保存 |

## 运行

在仓库根目录的 PowerShell 执行。数据检查只读本地文件。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --check-only --per-dataset 0
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --check-only
conda run -n share-with-care-4060 python -m pytest -q privacy_benchmark/tests
```

直接测评使用本机 Ollama 和当前部署所用的 4,096 token 上下文。默认每套抽 5 条，固定种子为 42，并排除旧试跑用过的原文及重复项。

```powershell
conda run -n share-with-care-4060 python privacy_benchmark/run.py direct --run-id v1_quick
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --run-id v1_single
conda run -n share-with-care-4060 python privacy_benchmark/run.py campus --run-id v1_staged --staged
```

修改后用新的 `--run-id`。可复制 JSON 配置并用 `--config` 指定变体，也可在配置里指向不同的提示词文件。配置内部的数据和提示词路径相对于本测评目录。直接测评输出 `run_config.json`、`results.jsonl` 和 `summary.json`，并记录选中样本的 SHA-256。只有续跑同一次直接测评时才用原编号加 `--resume`。

旧命令 `python eval/run_benchmark.py` 仍可调用同一套校园测评。省略 `--output` 时，汇总写入 `runs/campus_时间戳/`。

历史全量基线使用 8,192 token 上下文，排除试跑及重复项后每个模型计划测 19,357 条。按历史口径复跑时设 `num_ctx` 为 8192，设 `per_dataset` 为 0。Ministral 的历史 RedacBench 运行中断于第 354 条，结果按原样归档。校园用例的实际推理依赖仓库当前能导入的 `core`。

初版已核对历史样本计划的摘要，并用每套各一条验证了直接测评，汇总见本地 `runs/v1_smoke/summary.json`。

原始数据、含原文的历史逐条结果和新运行结果均存放在 Git 忽略的位置。配置、数据指纹、汇总和测评代码可随代码版本提交。
在其他机器复现直接测评时，按 `data/manifest.json` 同步 `data/raw/`，并同步用来排除调试样本的 `baselines/qwen35_smoke/results.jsonl`。
