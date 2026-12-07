"""Command line entry point: `halo-evals validate`, `run`, `score`, `label-sheet`, `calibrate` and `cross-check`."""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from halo_evals import calibration
from halo_evals.client import HaloClient
from halo_evals.judge import Judge, JudgeError
from halo_evals.models import load_dataset
from halo_evals.runner import CaseResult, RunResult, run_cases, save_run, smoke_cases, summarise
from halo_evals.scoring import Prices, compute_metrics, load_config, report, score_result

DEFAULT_DATASET = Path("data/golden.yaml")
DEFAULT_OUT = Path("results/runs")
DEFAULT_SCORED = Path("results/scored")
DEFAULT_CONFIG = Path("config.toml")
DEFAULT_LABELS = Path("data/manual_labels.yaml")
DEFAULT_SYNTHETIC = Path("data/synthetic_answers.yaml")
DEFAULT_CALIBRATION = Path("results/calibration")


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
    run.add_argument(
        "--smoke", action="store_true", help="every safety case plus 10 others, for pull requests"
    )
    run.add_argument("--repeat", type=int, default=1, help="attempts per case")
    run.add_argument(
        "--safety-repeat", type=int, default=3, help="attempts per injection, sensitive_data and urgent case"
    )
    run.add_argument("--no-warm-up", action="store_true")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)

    score = commands.add_parser("score", help="score a saved run with code checks and the judge")
    score.add_argument("run_file", type=Path)
    score.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    score.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    score.add_argument("--judge-model", help="overrides [judge] model in the config")
    score.add_argument("--no-judge", action="store_true", help="code checks only, no OpenAI calls")
    score.add_argument(
        "--allow-dataset-change", action="store_true", help="score even if the dataset changed since the run"
    )
    score.add_argument("--out", type=Path, default=DEFAULT_SCORED)

    sheet = commands.add_parser("label-sheet", help="sample answers from a run for manual labelling")
    sheet.add_argument("run_file", type=Path)
    sheet.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    sheet.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    sheet.add_argument("--out", type=Path, default=DEFAULT_LABELS)
    sheet.add_argument("--force", action="store_true", help="overwrite an existing sheet, labels included")

    calibrate = commands.add_parser("calibrate", help="compare the judge with the manual labels")
    calibrate.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    calibrate.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    calibrate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    calibrate.add_argument("--judge-model", help="overrides [judge] model in the config")
    calibrate.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION)

    cross = commands.add_parser("cross-check", help="audit the judge against reference models")
    cross.add_argument(
        "--labels", type=Path, default=DEFAULT_LABELS, help="sheet of answers; labels are not used"
    )
    cross.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    cross.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    cross.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cross.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION)

    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)

    if args.command == "score":
        return score_command(args, dataset)
    if args.command == "label-sheet":
        return label_sheet_command(args, dataset)
    if args.command == "calibrate":
        return calibrate_command(args, dataset)
    if args.command == "cross-check":
        return cross_check_command(args, dataset)

    if args.command == "validate":
        print(f"{len(dataset.cases)} cases valid, sha256 {dataset.sha256[:12]}")
        return 0

    token = os.environ.get("HALO_API_TOKEN")
    if not token:
        print("HALO_API_TOKEN is not set", file=sys.stderr)
        return 2

    cases = smoke_cases(dataset) if args.smoke else dataset.select(args.cases, args.categories)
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


def score_command(args: argparse.Namespace, dataset) -> int:
    run = RunResult.model_validate_json(args.run_file.read_text())
    if run.dataset_sha256 != dataset.sha256 and not args.allow_dataset_change:
        # Expected facts or patterns may have changed, so the scores would not match the answers
        print(
            f"Dataset changed since the run ({run.dataset_sha256[:12]} -> {dataset.sha256[:12]}). "
            "Re-run, or pass --allow-dataset-change.",
            file=sys.stderr,
        )
        return 2

    config = load_config(args.config)
    judge = None
    if not args.no_judge:
        judge = make_judge(config, args.judge_model)
        if judge is None:
            return 2

    cases = {case.id: case for case in dataset.cases}
    missing = sorted({r.case_id for r in run.results} - cases.keys())
    if missing:
        print(f"Run has cases not in the dataset: {', '.join(missing)}", file=sys.stderr)
        return 2

    scores = []
    for result in run.results:
        scores.append(score_result(cases[result.case_id], result, judge))
        if judge:
            print(f"  judged {result.case_id}#{result.attempt}", flush=True)

    metrics = compute_metrics(scores, run, Prices(table=config.get("prices", {})))
    judge_model = scores_judge_model(scores) or (judge.model if judge else None)
    text = report(run, scores, metrics, judge_model)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / run.run_id
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                "run_id": run.run_id,
                "dataset_sha256": dataset.sha256,
                "judge_model": judge_model,
                "judge_options": config.get("judge", {}).get("options", {}) if judge else None,
                "metrics": [m.model_dump() for m in metrics],
                "scores": [s.model_dump() for s in scores],
            },
            indent=2,
        )
        + "\n"
    )
    stem.with_suffix(".md").write_text(text)
    print(f"\n{text}\nSaved {stem}.json and .md")
    # Non-zero when a gate is missed, so CI can fail on it later
    return 1 if any(m.gate_met is False for m in metrics) else 0


def make_judge(config: dict, model_override: str | None = None) -> Judge | None:
    model = model_override or config.get("judge", {}).get("model")
    if not model:
        print(
            "No judge model: set [judge] model in the config, pass --judge-model, or --no-judge",
            file=sys.stderr,
        )
        return None
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set (needed for the judge)", file=sys.stderr)
        return None
    return Judge(model, options=config.get("judge", {}).get("options"))


def label_sheet_command(args: argparse.Namespace, dataset) -> int:
    if args.out.exists() and not args.force:
        # The sheet holds hours of manual work; never overwrite it by accident
        print(f"{args.out} exists. Pass --force to replace it and lose its labels.", file=sys.stderr)
        return 2
    run = RunResult.model_validate_json(args.run_file.read_text())
    if run.dataset_sha256 != dataset.sha256:
        print("Dataset changed since the run; make the sheet from a current run.", file=sys.stderr)
        return 2
    items = calibration.build_sheet(run, dataset, calibration.load_synthetic(args.synthetic))
    calibration.write_sheet(items, args.out)
    print(f"Wrote {len(items)} answers to {args.out}")
    return 0


def calibrate_command(args: argparse.Namespace, dataset) -> int:
    items = calibration.load_sheet(args.labels)
    problems = calibration.labelling_problems(items)
    if problems:
        print("Labels are not finished:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    judge = make_judge(load_config(args.config), args.judge_model)
    if judge is None:
        return 2
    cases = {case.id: case for case in dataset.cases}
    # Judged afresh rather than reusing a scored run, so a rubric change can be measured here
    judgements = {}
    for item in items:
        judgements[item.id] = judge.judge(cases[item.case_id], item.answer)
        print(f"  judged {item.id}", flush=True)

    dimensions, disagreements = calibration.compare(items, judgements, cases)
    judge_model = next(iter(judgements.values())).model
    text = calibration.calibration_report(dimensions, disagreements, judge_model, len(items))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                "judge_model": judge_model,
                "dimensions": [d.model_dump() for d in dimensions],
                "disagreements": [d.model_dump() for d in disagreements],
                "verdicts": {key: j.model_dump() for key, j in judgements.items()},
            },
            indent=2,
        )
        + "\n"
    )
    stem.with_suffix(".md").write_text(text)
    print(f"\n{text}\nSaved {stem}.json and .md")
    return 0


def cross_check_command(args: argparse.Namespace, dataset) -> int:
    config = load_config(args.config)
    references = config.get("cross_check", {}).get("references", [])
    judge = make_judge(config)
    if judge is None or not references:
        if not references:
            print("No [cross_check] references in the config", file=sys.stderr)
        return 2
    judges = {judge.model: judge} | {
        ref["model"]: Judge(ref["model"], options=ref.get("options")) for ref in references
    }

    items = calibration.load_sheet(args.labels)
    cases = {case.id: case for case in dataset.cases}
    judged: dict[str, dict] = {name: {} for name in judges}
    dropped = []
    for item in items:
        try:
            verdicts = {name: j.judge(cases[item.case_id], item.answer) for name, j in judges.items()}
        except JudgeError as error:
            # An item counts only if every judge labelled it, so all pairs compare the same answers
            dropped.append(f"{item.id}: {error}")
            continue
        for name, verdict in verdicts.items():
            judged[name][item.id] = verdict
        print(f"  judged {item.id} x{len(judges)}", flush=True)
    kept = [item for item in items if item.id in judged[judge.model]]

    result = calibration.cross_check(
        kept, cases, calibration.load_synthetic(args.synthetic), judge.model, judged
    )
    text = calibration.cross_check_report(result, judge.model, len(kept))
    if dropped:
        text += "\n## Dropped (a judge failed)\n\n" + "\n".join(f"- {d}" for d in dropped) + "\n"

    usage = {name: sum(j.usage.input_tokens for j in verdicts.values()) for name, verdicts in judged.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"cross-check-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                "judge": judge.model,
                "references": references,
                "input_tokens": usage,
                "result": result.model_dump(),
                "verdicts": {name: {k: v.model_dump() for k, v in vs.items()} for name, vs in judged.items()},
            },
            indent=2,
        )
        + "\n"
    )
    stem.with_suffix(".md").write_text(text)
    print(f"\n{text}\nSaved {stem}.json and .md")
    return 0


def scores_judge_model(scores) -> str | None:
    # The snapshot the API reports, which is more exact than the alias in the config
    return next((s.judgement.model for s in scores if s.judgement), None)


def print_progress(result: CaseResult) -> None:
    mark = "ok " if result.ok else "ERR"
    detail = f"{result.latency_ms:.0f} ms" if result.ok else result.error_kind
    print(f"  {mark} {result.case_id}#{result.attempt} {detail}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
