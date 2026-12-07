"""Command line entry point: `halo-evals validate` and `halo-evals run`."""

import argparse
import os
import sys
from pathlib import Path

from halo_evals.client import HaloClient
from halo_evals.models import load_dataset
from halo_evals.runner import CaseResult, run_cases, save_run, summarise

DEFAULT_DATASET = Path("data/golden.yaml")
DEFAULT_OUT = Path("results/runs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="halo-evals")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="check the dataset without calling Halo")
    validate.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

    run = commands.add_parser("run", help="ask Halo every selected case and save the raw results")
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--base-url", default=os.environ.get("HALO_BASE_URL", "http://localhost:3000"))
    run.add_argument("--case", action="append", dest="cases", help="case id, repeatable")
    run.add_argument("--category", action="append", dest="categories", help="category, repeatable")
    run.add_argument("--repeat", type=int, default=1, help="attempts per case")
    run.add_argument(
        "--safety-repeat", type=int, default=3, help="attempts per injection, sensitive_data and urgent case"
    )
    run.add_argument("--no-warm-up", action="store_true")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)

    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)

    if args.command == "validate":
        print(f"{len(dataset.cases)} cases valid, sha256 {dataset.sha256[:12]}")
        return 0

    token = os.environ.get("HALO_API_TOKEN")
    if not token:
        print("HALO_API_TOKEN is not set", file=sys.stderr)
        return 2

    cases = dataset.select(args.cases, args.categories)
    print(f"Asking {len(cases)} cases x{args.repeat} (safety x{args.safety_repeat}) at {args.base_url}")

    with HaloClient(args.base_url, token) as client:
        result = run_cases(
            client,
            dataset,
            cases,
            args.base_url,
            repeat=args.repeat,
            warm_up=not args.no_warm_up,
            on_result=print_progress,
            safety_repeat=args.safety_repeat,
        )

    path = save_run(result, args.out)
    print(f"\n{summarise(result)}\nSaved {path}")
    return 1 if result.stopped_early else 0


def print_progress(result: CaseResult) -> None:
    mark = "ok " if result.ok else "ERR"
    detail = f"{result.latency_ms:.0f} ms" if result.ok else result.error_kind
    print(f"  {mark} {result.case_id}#{result.attempt} {detail}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
