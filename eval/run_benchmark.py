"""Compatibility entry point for the consolidated campus benchmark."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_benchmark.runners.campus_eval import BenchmarkCase, main, rules_check, run_benchmark

__all__ = ["BenchmarkCase", "main", "rules_check", "run_benchmark"]


if __name__ == "__main__":
    main()
