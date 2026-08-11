from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data_processing import build_summary
from src.predict import build_december_predictions, build_validation_predictions, load_model
from src.reporting import generate_report
from src.train import run_training


def run_pipeline(
    train_path: str | Path = "train-test.csv",
    validation_path: str | Path = "validation.csv",
    december_path: str | Path = "december-chart-inputs.csv",
    predictions_path: str | Path = "validation_predictions.csv",
    december_output_path: str | Path = Path("data") / "december_chart_inputs.csv",
    report_path: str | Path = Path("report") / "assessment_report.pdf",
) -> dict[str, object]:
    training = run_training(train_path=train_path)
    model = load_model(training["model_path"])

    validation_predictions = build_validation_predictions(model, validation_path)
    predictions_path = Path(predictions_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    validation_predictions.to_csv(predictions_path, index=False)

    december_predictions = build_december_predictions(model, december_path)
    december_output_path = Path(december_output_path)
    december_output_path.parent.mkdir(parents=True, exist_ok=True)
    december_predictions.to_csv(december_output_path, index=False)

    subprocess.run(
        [
            sys.executable,
            "score.py",
            "--predictions",
            str(predictions_path),
            "--december-predictions",
            str(december_output_path),
        ],
        check=True,
    )

    train_summary = training["train_summary"]
    validation_summary = build_summary("validation", pd.read_csv(validation_path))
    december_summary = build_summary("december", pd.read_csv(december_path))
    report_file = generate_report(
        output_path=report_path,
        train_summary=train_summary,
        validation_summary=validation_summary,
        december_summary=december_summary,
        results=training["results"],
        cutoff_date=training["cutoff_date"],
        best_model_name=training["best_model"].name,
        chart_path=Path("scorer_results") / "candidate_december.png",
        prediction_rows=len(validation_predictions),
    )

    return {
        "training": training,
        "validation_predictions": predictions_path,
        "december_predictions": december_output_path,
        "report": report_file,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full Spotter assessment pipeline.")
    parser.add_argument("--train-path", default="train-test.csv")
    parser.add_argument("--validation-path", default="validation.csv")
    parser.add_argument("--december-path", default="december-chart-inputs.csv")
    parser.add_argument("--predictions-path", default="validation_predictions.csv")
    parser.add_argument("--december-output-path", default=str(Path("data") / "december_chart_inputs.csv"))
    parser.add_argument("--report-path", default=str(Path("report") / "assessment_report.pdf"))
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_pipeline(
        train_path=args.train_path,
        validation_path=args.validation_path,
        december_path=args.december_path,
        predictions_path=args.predictions_path,
        december_output_path=args.december_output_path,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
