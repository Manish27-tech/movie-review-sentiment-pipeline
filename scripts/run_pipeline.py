"""Run training and print a compact verification summary."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete sentiment pipeline")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    command = [
        sys.executable,
        "-m",
        "src.train",
        "--cv-folds",
        str(args.cv_folds),
        "--test-size",
        str(args.test_size),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    print("\nVerification summary")
    print(f"accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']} roc_auc={metrics['roc_auc']}")
    print(f"confusion_matrix={metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
