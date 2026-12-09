"""Run the frozen privacy benchmark cases with a named output directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_script(name, arguments, env=None, budget=None):
    command = [sys.executable, "-B", "-X", "utf8", str(ROOT / "runners" / name), *map(str, arguments)]
    try:
        return subprocess.run(command, cwd=ROOT, env=env, timeout=budget, check=False).returncode
    except subprocess.TimeoutExpired:
        print(f"测评达到 {budget:g} 秒的运行上限。可调整 budget_seconds 或样本数。", file=sys.stderr)
        return 124


def run_direct(args, profile, output):
    count = profile["per_dataset"] if args.per_dataset is None else args.per_dataset
    command = [
        "--data-dir", ROOT / profile["data_dir"],
        "--ollama-host", profile["ollama_host"],
        "--model", profile["model"],
        "--seed", profile["seed"],
        "--num-ctx", profile["num_ctx"],
        "--num-predict", profile["num_predict"],
        "--timeout", profile["timeout"],
        "--per-dataset", count,
    ]
    if profile.get("agent_v2"):
        command.append("--agent-v2")
    elif profile.get("prompt_file"):
        command += ["--prompt-file", ROOT / profile["prompt_file"]]
    if profile.get("expected_cases_sha256") and args.per_dataset is None:
        command += ["--expected-cases-sha256", profile["expected_cases_sha256"]]
    if profile.get("log_every"):
        command += ["--log-every", profile["log_every"]]
    if profile.get("model_digest"):
        command += ["--model-digest", profile["model_digest"]]
    if profile.get("exclude_results"):
        command += ["--exclude-results", ROOT / profile["exclude_results"]]
    if profile.get("exclude_case_ids"):
        command += ["--exclude-case-ids", ROOT / profile["exclude_case_ids"]]
    if args.check_only:
        command.append("--check-only")
    else:
        command += ["--out-dir", output]
    if args.resume:
        command.append("--resume")
    return run_script("privacy_eval_full.py", command)


def run_campus(args, profile, output):
    cases_path = ROOT / profile["cases"]
    cases = read_json(cases_path)
    if not isinstance(cases, list) or not cases:
        raise ValueError("校园用例文件需要包含非空的 JSON 数组。")
    ids = [case.get("case_id") if isinstance(case, dict) else None for case in cases]
    if not all(isinstance(case_id, str) and case_id.strip() for case_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("校园用例的 case_id 必须非空且唯一。")
    if args.check_only:
        print(f"校园用例 {len(cases)} 条，case_id 唯一。")
        return 0

    host = urlsplit(profile["ollama_host"])
    if (
        host.scheme != "http" or host.hostname not in {"127.0.0.1", "localhost", "::1"}
        or host.username is not None or host.path not in {"", "/"} or host.query or host.fragment
    ):
        raise ValueError("应用测评需要本机 Ollama HTTP 地址。")
    modes = profile["modes"]
    if not isinstance(modes, list) or not modes or not all(isinstance(mode, str) and mode.strip() for mode in modes):
        raise ValueError("modes 需要填写一个或多个模型标签，或 rules。")
    staged = args.staged or profile.get("staged", False)
    agent_v1 = profile.get("agent_v1", False) and not args.baseline
    agent_v2 = profile.get("agent_v2", False) and not args.baseline
    if sum(map(bool, (staged, agent_v1, agent_v2))) > 1:
        raise ValueError("分阶段、V1 和 V2 测评需要使用各自的运行配置。")
    budget = profile.get("budget_seconds")
    if budget is not None and (not isinstance(budget, (float, int)) or budget <= 0):
        raise ValueError("budget_seconds 需要填写正数。")
    output.mkdir(parents=True, exist_ok=False)
    configuration = {
        **profile,
        "staged": staged,
        "agent_v1": agent_v1,
        "agent_v2": agent_v2,
        "case_count": len(cases),
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
    }
    (output / "run_config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    command = ["--modes", ",".join(modes), "--cases", cases_path, "--output", output / "summary.json"]
    if staged:
        command.append("--staged")
    if agent_v1:
        command.append("--agent-v1")
    if agent_v2:
        command.append("--agent-v2")
    if profile.get("case_details"):
        command += ["--details", output / "case_metrics.json"]
    env = os.environ | {
        "OLLAMA_BASE_URL": profile["ollama_host"],
        "OLLAMA_NUM_CTX": str(profile["num_ctx"]),
        "OLLAMA_REQUEST_TIMEOUT": str(profile["timeout"]),
    }
    return run_script("campus_eval.py", command, env=env, budget=budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="suite", required=True)
    direct = commands.add_parser("direct", help="公开数据集的本机模型测评")
    direct.add_argument("--per-dataset", type=int, help="覆盖每套数据的样本数，0 为全量")
    direct.add_argument("--resume", action="store_true", help="用完全相同的配置续跑当前编号")
    campus = commands.add_parser("campus", help="校园用例的应用链路测评")
    modes = campus.add_mutually_exclusive_group()
    modes.add_argument("--staged", action="store_true", help="启用分阶段复查")
    modes.add_argument("--baseline", action="store_true", help="使用原先的单轮流程")
    for command in (direct, campus):
        command.add_argument("--config", type=Path, help="使用指定的 JSON 配置")
        command.add_argument("--run-id", help="本次测评编号，例如 v1_smoke")
        command.add_argument("--check-only", action="store_true", help="校验数据，不调用模型")

    args = parser.parse_args()
    if args.run_id is not None and not RUN_ID.fullmatch(args.run_id):
        parser.error("--run-id 只接受字母、数字、下划线和连字符，首字符为字母或数字。")
    if not args.check_only and args.run_id is None:
        parser.error("运行测评时请填写 --run-id。")
    if args.check_only and getattr(args, "resume", False):
        parser.error("--check-only 和 --resume 不能同时使用。")

    output = RUNS / args.run_id if args.run_id else None
    if output is not None and not output.resolve().is_relative_to(RUNS):
        parser.error("输出目录必须在测评目录的 runs 下。")
    config_path = args.config or ROOT / "config" / f"{args.suite}_v1.json"
    try:
        profile = read_json(config_path)
        if not isinstance(profile, dict):
            raise ValueError("运行配置需要是 JSON 对象。")
        runner = run_direct if args.suite == "direct" else run_campus
        return runner(args, profile, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"测评启动失败。{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
