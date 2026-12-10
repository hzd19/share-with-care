# 分享有界 · Share with Care

**面向校园飞书协作的分享前隐私检查 Agent**  
**A Pre-Sharing Contextual Privacy Check Agent for Campus Feishu Collaboration**

[中文说明](#中文说明) | [English](#english)

---

<a id="中文说明"></a>
## 中文说明

### 1. 项目目的

在高校课程项目、社团组织与科研协作中，师生经常需要将一段聊天记录或通知文本转发给新的个人或群聊。原始会话中的个人信息（如姓名、学号、手机号、宿舍地址、健康状况等）未必适合新的接收范围：

* **手动删改**依赖个人经验，容易遗漏隐性或组合型隐私；
* **传统规则脱敏**缺乏上下文理解，往往“一刀切”过度删减，破坏沟通本身；
* **直接调用公网云端大模型**则可能把尚未脱敏的第三方隐私再次上传外泄。

**分享有界（Share with Care）** 的目标是在“保护隐私”与“保留必要信息”之间做出**情境化权衡**：结合**分享目的、目标受众与授权情况**，在本地识别风险、解释理由、生成修改稿，并经用户明确确认后，再将最终稿安全送达目标飞书群。

#### 效果示意

> **原文**：`小林因抑郁症治疗，本周无法参加。任务由小周接手，电话 138****1234。`  
> **情境**：转发至「跨组协作群」，目的为「说明任务交接」，电话未确认授权。  
> **建议修改稿**：`小林本周无法参加，任务由小周接手。`  
> **修改依据**：保留「人员安排」；省略「具体病因（与交接无关）」与「联系电话（未确认共享授权）」。

---

### 2. 核心功能

1. **情境澄清（Receive & Clarify）**  
   仅处理用户主动提交的文本；当缺失分享目的、目标受众或授权信息时，主动追问补全，不盲目改写。
2. **本地识别与可解释改写（Detect & Revise Locally）**  
   采用「规则检查器 + 本地小参数隐私模型（Ollama）」协同工作，定位直接标识符、准标识符与敏感属性，逐条给出风险位置与修改理由，并生成建议稿与保留/省略摘要。
3. **二次复查（Dual-Pass Review）**  
   在交付给用户前自动复查修改稿，同时防范**高危隐私残留**与**必要事实丢失**。
4. **强人工确认与受控发送（Confirm & Deliver）**  
   * 目标群采用后端别名白名单映射（前端不接触真实 Webhook 凭据）；
   * 用户确认后签发一次性确认令牌，绑定最终稿哈希与目标群——**一旦修改文本或切换目标群，旧确认自动失效**；
   * 发送超时或网络异常时明确提示人工核对，绝不盲目自动重发。

---

### 3. 系统框架与隐私边界

```mermaid
flowchart LR
    A["交互入口<br/>V1: 本地网页 / V2: 飞书机器人"] --> B["编排与强确认状态机<br/>追问澄清 · 草稿哈希 · 一次性令牌"]
    B --> C["本地隐私检查引擎 (不出端)<br/>规则检测 + 本地 LLM + 二次复查"]
    C --> B
    B -- "用户显式确认最终稿与目标群" --> D["受控发送适配器<br/>群别名白名单 · 签名推送"]
    D --> E["目标飞书群<br/>工作人员群 / 模拟公开群"]
```

* **V1 路线（本地网页 + 飞书群 Webhook）**：原文与风险分析全程留在用户本机（Ollama），仅用户确认后的终稿经飞书 Webhook 推送至指定测试群，严格满足**原文不出端**。
* **V2 扩展（飞书企业自建应用机器人）**：通过官方 SDK 长连接与交互卡片支持在飞书内直接私聊检查与确认（最小权限仅申请单聊读取与机器人发送）；在此模式下原文会经过飞书通道，但不经过第三方大模型云端，系统会在交互中如实告知该数据边界。

---

### 4. 伦理与安全设计

| 伦理维度 | 核心机制 |
| :--- | :--- |
| **隐私与最小留存** | 本地推理不出端；不默认读取全群历史消息；审计日志不存储敏感原文。 |
| **可解释性** | 每条修改建议均标出原文风险片段与具体依据，并附“保留 / 省略”摘要。 |
| **安全与可靠性** | 后端隔离发送凭据；未确认/改稿/非法目标自动拦截；模型或接口故障时 fail-closed 停止并提示。 |
| **人类负责制** | Agent 只提供建议，最终分享决策与发送动作由用户显式确认完成。 |
| **公平性与评测** | 离线评测覆盖 **16 条固定合成校园用例**（含性别/称谓配对测试）及 **3,499 条公开语料**（**PII-Bench-ZH Chat**、**RedacBench**），检验隐私清除、必要信息保留与误判差异。 |

---

### 5. 目录结构与快速开始

```text
share-with-care/
├── app/       # V1 本地检查与确认网页界面（Gradio）
├── core/      # 数据契约、规则检查、本地模型引擎、强确认状态机
├── feishu/    # V1 飞书群 Webhook 签名发送 / V2 应用机器人扩展
├── config/    # 群别名白名单与规则配置
├── eval/      # 旧测评命令的兼容入口
└── privacy_benchmark/ # 测评配置、数据、历史基线和回归测试
```

#### 3 分钟快速开始

先安装 Conda 和 Ollama。首次安装依赖和下载模型的时间取决于网络。

从仓库的全新检出开始，在根目录创建环境并安装依赖。

```bash
conda create -n share-with-care python=3.11 -y
conda activate share-with-care
pip install -r requirements.txt
```

在另一个终端运行 `ollama serve` 并保持运行。服务启动后，回到原终端下载模型并启动界面。

```bash
ollama pull qwen3.5:4b
cp .env.example .env
python app/web_ui.py
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，点击「载入示例」，选择「手动复制（微信 / QQ）」，点击「开始隐私检查」。核对最终稿与目标渠道，勾选确认，点击「确认并锁定」再点击「复制确认稿」，即可粘贴到微信或 QQ。**完整流程无需任何飞书配置。** 需要向飞书测试群实际发送时，可在本地 `.env` 中填写对应的 Webhook 和签名密钥。

#### 模型档位与本地硬件门槛

本系统全部推理运行在用户本机（Ollama），可按设备配置在两档模型间自由切换：

| 档位 | 推荐模型 | 建议硬件门槛 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **轻量默认档** | `qwen3.5:4b` | 普通笔记本即可（8–16 GB 内存，无独显亦可；Apple Silicon / 入门独显体验更佳） | 零飞书配置快速上手、日常轻度检查 |
| **高精度 V2 档** | `qwen3.5:9b-q4_K_M`（4,096 ctx） | **≥ 8 GB 显存独显**（如 RTX 4060 级别）或 **≥ 16 GB 统一内存 Apple Silicon Mac** | 启用隐私智能体 V2（分句限定 + 冲突重试），复现完整校园评测效果 |

启用高精度 **Agent V2** 流程只需在启动前拉取 `qwen3.5:9b-q4_K_M` 并设置环境变量（macOS / Linux / Windows 通用）：

```bash
ollama pull qwen3.5:9b-q4_K_M
OLLAMA_MODEL=qwen3.5:9b-q4_K_M OLLAMA_AGENT_V2=1 OLLAMA_NUM_CTX=4096 python app/web_ui.py
```

Windows 用户也可直接运行根目录的便捷脚本 `./start-local.ps1` 一键拉起（默认启动 V2，支持 `-AgentV1` / `-Baseline` / `-Staged` 参数复现不同历史流程）。详细评测对比见 [V2 测评分析](privacy_benchmark/baselines/agent_v2/README.md) · [V1 测评分析](privacy_benchmark/baselines/agent_v1/README.md)。

#### V2 飞书企业自建应用机器人启动

在飞书开放平台创建企业自建应用并开启机器人能力后，仅需申请以下**最小权限**：
- `im:message.p2p_msg:readonly`（仅接收用户主动发给机器人的单聊消息）
- `im:message:send_as_bot`（以机器人身份回复卡片及向白名单目标群发送确认稿）

在事件订阅中配置**使用长连接接收事件**，订阅 `im.message.receive_v1` 并开启卡片回传交互（`card.action.trigger`）。将机器人拉入测试群后，在本地 `.env` 填入 `FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_CHAT_ID_STAFF`、`FEISHU_CHAT_ID_PUBLIC`，保持 `ollama serve` 运行并启动：

```bash
python -m feishu.bot_client
```

> **V1 / V2 数据边界说明**：V1（本地网页 + Webhook）下原文与推理全程留在本机，**原文不出端**；V2（飞书应用机器人）下本机 Ollama 负责隐私推理，**原文会经飞书单聊通道传输，但不会上传任何第三方云端大模型**，每张交互卡片底部均会如实提示该边界。

在仓库根目录的另一个终端运行测试和基准评测，保持 Ollama 运行。

```bash
conda activate share-with-care
pytest -q
python eval/run_benchmark.py --modes rules,qwen3.5:4b
```

用运行编号保存新旧版本的对照结果。运行配置和历史结果见 [隐私测评归档](privacy_benchmark/README.md)，也可下载 [HTML 测评报告](privacy_benchmark/report.html) 后离线查看。

---

<a id="english"></a>
## English

### 1. Purpose

In campus courses, student clubs, and research teams using Feishu, forwarding messages across groups often creates unintended privacy leaks (names, student IDs, phone numbers, dorm addresses, health conditions, etc.). Manual redaction is error-prone, rigid regex masking often strips essential context, and sending raw messages to cloud LLMs risks exposing third-party data again.

**Share with Care** is a pre-sharing contextual privacy check agent that balances **privacy protection** and **communication utility**. Guided by the sharing **purpose, target audience, and authorization status**, it inspects text locally, explains each risk, suggests a revised draft, and delivers the final message to Feishu only after explicit human confirmation.

#### Example

> **Original**: `Xiaolin cannot attend this week due to depression treatment. Xiaozhou will take over the task; phone: 138****1234.`  
> **Context**: Cross-team group · Task handover · Phone sharing not confirmed.  
> **Suggested Revision**: `Xiaolin cannot attend this week. Xiaozhou will take over the task.`  
> **Rationale**: Kept task assignment; omitted medical condition (irrelevant to handover) and phone number (unverified authorization).

---

### 2. Key Capabilities

1. **Contextual Clarification**  
   Processes only user-submitted text. Automatically asks follow-up questions when sharing purpose, audience, or authorization is missing.
2. **Local Detection & Explainable Revision**  
   Combines deterministic rules with a local small LLM (via Ollama) to locate direct identifiers, quasi-identifiers, and sensitive attributes—providing clear rationales and a kept/omitted summary.
3. **Dual-Pass Review**  
   Re-checks generated revisions before user review to guard against both residual high-risk PII and excessive deletion of essential facts.
4. **Human-in-the-Loop Confirmation & Controlled Delivery**  
   * Maps target groups via backend-only aliases (Webhook URLs and secrets never reach the frontend);
   * Issues a one-time confirmation token bound to the final text hash and target group alias—**any edit or target change invalidates prior confirmation**;
   * Fails safely on timeouts/network ambiguity without blind retries.

---

### 3. Architecture & Privacy Boundaries

```mermaid
flowchart LR
    A["Input Surface<br/>V1: Local Web UI / V2: Feishu Bot"] --> B["Orchestrator & Confirmation Guard<br/>Clarification · Draft Hash · One-Time Token"]
    B --> C["Local Privacy Engine (On-Device)<br/>Rule Checker + Local LLM + Review Pass"]
    C --> B
    B -- "Explicit User Confirmation" --> D["Controlled Delivery Adapter<br/>Group Allowlist · Signed Webhook"]
    D --> E["Target Feishu Group<br/>Staff Group / Simulated Public Group"]
```

* **V1 (Local Web UI + Feishu Group Webhook)**: Raw text and privacy analysis stay strictly on the user's device; only the user-confirmed revision is sent to the target Feishu group.
* **V2 Extension (Feishu App Bot)**: Adds direct chat and interactive card confirmation via official SDK long connection with least-privilege scopes (`p2p` receive + bot send). In this mode, raw text transits Feishu's platform (though never third-party LLM APIs), and this boundary is transparently disclosed.

---

### 4. Ethical & Safety Guardrails

| Dimension | Design Mechanism |
| :--- | :--- |
| **Privacy & Minimization** | On-device inference; no bulk chat history scraping; audit logs never store raw sensitive text. |
| **Explainability** | Highlights risky spans with explicit reasons plus a concise kept/omitted summary. |
| **Safety & Reliability** | Backend credential isolation; strict send gating; fail-closed behavior on model/API errors. |
| **Accountability** | The agent advises; the user explicitly verifies and authorizes every outbound message. |
| **Fairness & Evaluation** | Offline evaluation on **16 fixed synthetic campus cases** (including paired gender/role tests) and **3,499 public benchmark samples** (**PII-Bench-ZH Chat**, **RedacBench**) to verify privacy removal, utility retention, and disparity. |

---

### 5. Structure & Quick Start

```text
share-with-care/
├── app/       # V1 local inspection & confirmation web UI (Gradio)
├── core/      # Data schemas, rule checker, local LLM engine, confirmation guard
├── feishu/    # V1 signed Feishu Webhook sender / V2 app bot extension
├── config/    # Group alias allowlist & rule definitions
├── eval/      # Compatibility entry point for the original benchmark command
└── privacy_benchmark/ # Benchmark configurations, data, baselines and tests
```

#### 3-minute quick start

Install Conda and Ollama first. Initial dependency installation and model download times depend on your connection.

From the root of a fresh checkout, create the environment and install the dependencies.

```bash
conda create -n share-with-care python=3.11 -y
conda activate share-with-care
pip install -r requirements.txt
```

Run `ollama serve` in a separate terminal and leave it running. Once Ollama is running, return to the original terminal to download the model and launch the UI.

```bash
ollama pull qwen3.5:4b
cp .env.example .env
python app/web_ui.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860), click **载入示例** (Load example), select **手动复制（微信 / QQ）** (Manual copy), and click **开始隐私检查** (Start privacy check). Review the final draft and channel, check the acknowledgement box, click **确认并锁定** (Confirm and lock), then click **复制确认稿** (Copy confirmed draft). Paste the draft into WeChat or QQ. **The full workflow requires zero Feishu configuration.** For optional live delivery to a Feishu test group, fill in its Webhook and signing secret in your local `.env`.

#### Model Tiers & Hardware Requirements

All privacy inference runs locally via Ollama. Choose a model tier based on your hardware:

| Tier | Recommended Model | Suggested Hardware | Best For |
| :--- | :--- | :--- | :--- |
| **Lightweight (Default)** | `qwen3.5:4b` | Standard laptop (8–16 GB RAM, CPU/iGPU works; Apple Silicon or entry GPU recommended) | Zero-Feishu quick start & everyday drafting |
| **High-Precision (Agent V2)** | `qwen3.5:9b-q4_K_M` (4,096 ctx) | **≥ 8 GB VRAM GPU** (e.g., RTX 4060 class) or **Apple Silicon Mac with ≥ 16 GB unified memory** | Full Agent V2 (clause-scoped editing + conflict retry) & benchmark reproduction |

To run **Agent V2** on macOS, Linux, or Windows:

```bash
ollama pull qwen3.5:9b-q4_K_M
OLLAMA_MODEL=qwen3.5:9b-q4_K_M OLLAMA_AGENT_V2=1 OLLAMA_NUM_CTX=4096 python app/web_ui.py
```

Windows users can alternatively run `./start-local.ps1` (launches V2 by default; supports `-AgentV1`, `-Baseline`, and `-Staged` switches). See [V2 Benchmark Analysis](privacy_benchmark/baselines/agent_v2/README.md) · [V1 Benchmark Analysis](privacy_benchmark/baselines/agent_v1/README.md).

#### V2 Feishu Self-Built App Bot

Create a Feishu self-built app with Bot capability enabled and grant only the **least-privilege scopes**:
- `im:message.p2p_msg:readonly` (receive direct messages proactively sent to the bot)
- `im:message:send_as_bot` (reply with interactive cards and send confirmed drafts to allowlisted groups)

Enable **Long Connection** in Event Subscriptions, subscribe to `im.message.receive_v1`, and enable interactive card callbacks (`card.action.trigger`). Add the bot to your test groups, fill in `FEISHU_APP_ID`, `FEISHU_APP_SECRET`, `FEISHU_CHAT_ID_STAFF`, and `FEISHU_CHAT_ID_PUBLIC` in your local `.env`, keep `ollama serve` running, and launch:

```bash
python -m feishu.bot_client
```

> **V1 vs. V2 Data Boundary**: In V1 (Local Web UI + Webhook), raw text and inference remain strictly on-device. In V2 (Feishu App Bot), privacy inference still runs locally on Ollama—raw text transits Feishu's P2P channel but is **never uploaded to any third-party cloud LLM**, and every card discloses this boundary.

With Ollama still running, run the tests and benchmark from another terminal at the repository root.

```bash
conda activate share-with-care
pytest -q
python eval/run_benchmark.py --modes rules,qwen3.5:4b
```

Use a run ID to compare results across versions. See the [privacy benchmark archive](privacy_benchmark/README.md) or download the [HTML report](privacy_benchmark/report.html) for offline viewing.
