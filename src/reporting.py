from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .data_processing import DatasetSummary
from .train import ModelResult


def _summary_lines(summary: DatasetSummary) -> list[str]:
    lines = [
        f"Dataset: {summary.name}",
        f"Rows: {summary.rows}",
        f"Columns: {', '.join(summary.columns)}",
        f"Duplicate load_id values: {'n/a' if summary.duplicate_ids is None else summary.duplicate_ids}",
        f"Duplicate full rows: {summary.duplicate_full_rows}",
        f"Date range: {summary.date_min} to {summary.date_max}" if summary.date_min and summary.date_max else "Date range: n/a",
    ]
    if summary.missing_counts:
        lines.append("Missing values:")
        for column, count in summary.missing_counts.items():
            lines.append(f"  {column}: {count}")
    else:
        lines.append("Missing values: none")
    return lines


def _model_lines(results: list[ModelResult]) -> list[str]:
    lines = ["Model comparison:"]
    for result in results:
        lines.append(
            f"  {result.name}: MAE={result.metrics.mae:.4f}, RMSE={result.metrics.rmse:.4f}, R2={result.metrics.r2:.4f}"
        )
    return lines


def _text_page(title: str, sections: list[str]) -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.05, 0.96, title, fontsize=20, fontweight="bold", va="top", ha="left")

    y = 0.90
    for section in sections:
        wrapped = fill(section, width=108)
        lines = wrapped.splitlines()
        height = 0.027 * max(1, len(lines))
        ax.text(0.05, y, wrapped, fontsize=11, va="top", ha="left")
        y -= height + 0.015
        if y < 0.08:
            break

    return fig


def _chart_page(chart_path: Path, caption: str) -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.07, 0.17, 0.86, 0.70])
    ax.axis("off")
    image = plt.imread(chart_path)
    ax.imshow(image)
    fig.text(0.05, 0.94, caption, fontsize=18, fontweight="bold", ha="left", va="top")
    return fig


def generate_report(
    output_path: str | Path,
    train_summary: DatasetSummary,
    validation_summary: DatasetSummary,
    december_summary: DatasetSummary,
    results: list[ModelResult],
    cutoff_date: str,
    best_model_name: str,
    chart_path: str | Path,
    prediction_rows: int,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chart_path = Path(chart_path)
    with PdfPages(output_path) as pdf:
        intro_sections = [
            "This report summarizes the data exploration, model comparison, validation setup, and final outputs for the Spotter freight rate assessment.",
            "Target variable: posted_rate.",
            f"Validation split: chronological cutoff at {cutoff_date}, which preserves time order and better reflects future prediction conditions.",
            "The labeled data spans January through October 2025, while the final prediction sets cover November and December 2025.",
        ]
        pdf.savefig(_text_page("Spotter Machine Learning Engineer Assessment", intro_sections), bbox_inches="tight")
        plt.close("all")

        exploration_sections = _summary_lines(train_summary) + ["", *_summary_lines(validation_summary), "", *_summary_lines(december_summary)]
        pdf.savefig(_text_page("Data Exploration and Quality", exploration_sections), bbox_inches="tight")
        plt.close("all")

        modeling_sections = [
            "Data-quality issues: missing weight and market_index values; non-positive weight values were treated as invalid before imputation; the target distribution is strongly right-skewed; unseen validation cities required handle_unknown='ignore' in the encoder.",
            "Preprocessing: numeric median imputation with missing indicators, categorical one-hot encoding, and engineered geometry/date features.",
            "Models considered: Ridge regression, Elastic Net, Random Forest, and HistGradientBoostingRegressor.",
            f"Best model: {best_model_name}.",
        ] + _model_lines(results)
        pdf.savefig(_text_page("Modeling Approach", modeling_sections), bbox_inches="tight")
        plt.close("all")

        final_sections = [
            f"validation_predictions.csv contains {prediction_rows} rows with the required load_id,predicted_rate columns.",
            "The final model was retrained on all labeled data after selecting the best validation performer.",
            "The December chart below was produced after scoring the submitted December predictions.",
        ]
        pdf.savefig(_text_page("Final Outputs", final_sections), bbox_inches="tight")
        plt.close("all")

        if chart_path.is_file():
            pdf.savefig(_chart_page(chart_path, "December 2025 Predicted Load Rate"), bbox_inches="tight")
            plt.close("all")

    return output_path
