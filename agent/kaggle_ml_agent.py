#!/usr/bin/env python3
"""KaggleMLAgent — automate Kaggle competition workflow with built-in diagnostics.

Born from the Name That LLM competition (LB 0.331 -> 0.443).

Commands:
    python kaggle_ml_agent.py status    <kernel>
    python kaggle_ml_agent.py logs      <kernel> [--pattern REGEX]
    python kaggle_ml_agent.py diagnose  <kernel>
    python kaggle_ml_agent.py watch     <kernel> [--interval 600]
    python kaggle_ml_agent.py submit    <kernel> <version> <message>
    python kaggle_ml_agent.py scores    <competition>
    python kaggle_ml_agent.py push      <dir>

Auth: Kaggle API token at ~/.kaggle/kaggle.json or ~/.kaggle/access_token.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except ImportError:
    sys.exit("pip install kaggle six pandas pyarrow")

# Error signatures discovered the hard way. (pattern, severity, diagnosis, fix)
ERROR_SIGNATURES: list[tuple[str, str, str, str]] = [
    (r"non-finite loss|loss=nan|loss=NaN", "CRITICAL",
     "NaN loss during training",
     "Use fp32 (no autocast), disable gradient checkpointing, freeze most layers, lower LR, clip grads."),
    (r"CUDA out of memory|CUDA OOM", "CRITICAL",
     "GPU memory exhausted",
     "Reduce batch/MAX_LEN, enable gradient checkpointing cautiously, or use CPU mode."),
    (r"Maximum batch GPU session count of 2 reached", "CRITICAL",
     "GPU session quota full",
     "Push a CPU placeholder version to the queued kernel to free its slot; or wait."),
    (r"Submission not allowed.*internet access", "CRITICAL",
     "Internet-enabled kernel cannot be submitted",
     "Set enable_internet=false in kernel-metadata.json and save a new version."),
    (r"exceeded the allowed runtime", "CRITICAL",
     "Submission notebook exceeded competition runtime limit",
     "Reduce training epochs/folds; hidden dataset may be larger. Verify a score is actually produced."),
    (r"invalidModelSources.*\[.+\]", "ERROR",
     "Model source cannot be mounted",
     "Verify owner/slug/framework/instance/version via model_instance_get; some models are not mountable."),
    (r"config id2label.*LABEL_0", "WARN",
     "Model has placeholder 2-class head, not trained for this task",
     "Treat model as encoder only; add your own head or fine-tune."),
    (r"FAILED:|Traceback \(most recent call last\)", "ERROR",
     "Runtime exception",
     "Read the full log tail for the exact line."),
    (r"OOF balanced accuracy: 0\.0[0-9]{1,3}$", "WARN",
     "Near-random OOF (likely degenerate single-class prediction)",
     "Check label mapping, class head initialization, and training dynamics."),
    (r"ModuleNotFoundError: No module named 'kaggle'", "WARN",
     "Python env reset",
     "pip install kaggle six pandas pyarrow"),
]


class KaggleMLAgent:
    def __init__(self) -> None:
        self.api = KaggleApi()
        self.api.authenticate()

    # ---------- core ----------
    def status(self, kernel: str) -> str:
        r = self.api.kernels_status(kernel)
        return str(getattr(r, "status", r))

    def raw_logs(self, kernel: str) -> list[str]:
        try:
            blob = self.api.kernels_logs(kernel)
        except Exception as e:
            return [f"[log error] {e}"]
        out: list[str] = []
        for line in blob.splitlines():
            try:
                obj = json.loads(line.lstrip(","))
                out.append(str(obj.get("data", "")))
            except Exception:
                continue
        return out

    def logs(self, kernel: str, pattern: str | None = None) -> list[str]:
        lines = self.raw_logs(kernel)
        if not pattern:
            return lines
        rx = re.compile(pattern, re.I)
        return [l for l in lines if rx.search(l)]

    def diagnose(self, kernel: str) -> list[dict[str, str]]:
        findings: list[dict[str, str]] = []
        for line in self.raw_logs(kernel):
            for pat, sev, diag, fix in ERROR_SIGNATURES:
                if re.search(pat, line, re.I):
                    findings.append({
                        "severity": sev,
                        "evidence": line.strip()[:160],
                        "diagnosis": diag,
                        "fix": fix,
                    })
                    break
        # de-dup by diagnosis
        seen: set[str] = set()
        uniq = []
        for f in findings:
            if f["diagnosis"] in seen:
                continue
            seen.add(f["diagnosis"])
            uniq.append(f)
        return uniq

    def watch(self, kernel: str, interval: int = 600, timeout: int = 43200) -> str:
        start = time.time()
        while time.time() - start < timeout:
            st = self.status(kernel)
            print(f"[{time.strftime('%H:%M:%S')}] {kernel}: {st}", flush=True)
            if "COMPLETE" in st or "ERROR" in st:
                return st
            time.sleep(interval)
        return "TIMEOUT"

    def submit(self, kernel: str, version: int, message: str, file_name: str = "submission.parquet") -> Any:
        return self.api.competition_submit_code(
            file_name=file_name,
            message=message,
            competition=self._competition_of(kernel),
            kernel=kernel,
            kernel_version=version,
        )

    def scores(self, competition: str, limit: int = 10) -> list[dict[str, Any]]:
        out = []
        for s in list(self.api.competition_submissions(competition))[:limit]:
            out.append({
                "date": str(getattr(s, "date", ""))[:19],
                "description": getattr(s, "description", ""),
                "public_score": getattr(s, "public_score", None),
                "status": getattr(getattr(s, "status", None), "name", getattr(s, "status", None)),
            })
        return out

    def push(self, directory: str) -> Any:
        return self.api.kernels_push(directory)

    # ---------- helpers ----------
    @staticmethod
    def _competition_of(kernel: str) -> str:
        env = os.environ.get("KAGGLE_COMPETITION")
        if env:
            return env
        # Default to the competition this agent was born in; override via env.
        return "name-that-llm"


def main() -> None:
    ap = argparse.ArgumentParser(description="KaggleMLAgent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_kernel(name: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        p.add_argument("kernel")
        return p

    add_kernel("status")
    p = add_kernel("logs")
    p.add_argument("--pattern")
    add_kernel("diagnose")
    p = add_kernel("watch")
    p.add_argument("--interval", type=int, default=600)
    p.add_argument("--timeout", type=int, default=43200)
    p = add_kernel("submit")
    p.add_argument("version", type=int)
    p.add_argument("message")
    p.add_argument("--file", default="submission.parquet")
    p = sub.add_parser("scores")
    p.add_argument("competition")
    p.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("push")
    p.add_argument("directory")

    args = ap.parse_args()
    agent = KaggleMLAgent()

    if args.cmd == "status":
        print(agent.status(args.kernel))
    elif args.cmd == "logs":
        for line in agent.logs(args.kernel, args.pattern):
            print(line.rstrip()[:300])
    elif args.cmd == "diagnose":
        findings = agent.diagnose(args.kernel)
        if not findings:
            print("No known issues detected.")
        for f in findings:
            print(f"[{f['severity']}] {f['diagnosis']}")
            print(f"  evidence: {f['evidence']}")
            print(f"  fix:      {f['fix']}")
    elif args.cmd == "watch":
        print("final:", agent.watch(args.kernel, args.interval, args.timeout))
    elif args.cmd == "submit":
        print(agent.submit(args.kernel, args.version, args.message, args.file))
    elif args.cmd == "scores":
        for row in agent.scores(args.competition, args.limit):
            print(f"{row['date']} | {row['description'][:44]:<44} | {str(row['public_score']):<6} | {row['status']}")
    elif args.cmd == "push":
        print(agent.push(args.directory))


if __name__ == "__main__":
    main()
