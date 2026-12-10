"""Pipeline ETL do bonus para gerar o resumo de notas por variedade."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab.eda_module.analysis import missing_values_report, rating_stats_by_variety
from lab.pandas_module.transformations import clean_ratings, load_wines


EXPECTED_COLUMNS = {"name", "region", "variety", "rating", "notes"}
OUTPUT_DIR = Path("lab/outputs/bonus")
SUMMARY_CSV = OUTPUT_DIR / "summary.csv"
SUMMARY_MD = OUTPUT_DIR / "summary.md"


class PipelineError(Exception):
    """Erro explicito de entrada ou validacao do pipeline."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gere o resumo ETL de vinhos.")
    parser.add_argument(
        "--input",
        default="lab/data/train_sample.csv",
        help="Caminho do CSV de entrada.",
    )
    return parser.parse_args()


def remove_old_outputs() -> None:
    for path in (SUMMARY_CSV, SUMMARY_MD):
        if path.exists():
            path.unlink()


def validate_source(df: pd.DataFrame) -> None:
    if df.empty:
        raise PipelineError("A entrada esta vazia.")

    missing_columns = sorted(EXPECTED_COLUMNS.difference(df.columns))
    if missing_columns:
        raise PipelineError(
            "Faltam colunas esperadas: " + ", ".join(missing_columns)
        )


def normalize_variety(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    result = df.copy()
    variety = result["variety"].astype("string").str.strip()
    unknown_mask = variety.isna() | variety.eq("")
    unknown_count = int(unknown_mask.sum())
    result["variety"] = variety.mask(unknown_mask, "Unknown")
    return result, unknown_count


def validate_result(df: pd.DataFrame) -> None:
    if df.empty:
        raise PipelineError("Nao restaram registros validos apos a limpeza.")
    if "rating" not in df.columns or not pd.api.types.is_numeric_dtype(df["rating"]):
        raise PipelineError("A coluna rating nao esta no formato numerico.")
    if df["rating"].isna().any():
        raise PipelineError("Existem ratings nulos apos a limpeza.")
    if not np.isfinite(df["rating"].to_numpy(dtype=float)).all():
        raise PipelineError("Existem ratings infinitos apos a limpeza.")
    if df["variety"].isna().any():
        raise PipelineError("Existem variedades nulas apos a normalizacao.")
    if df["variety"].astype(str).str.strip().eq("").any():
        raise PipelineError("Existem variedades vazias apos a normalizacao.")


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    stats = rating_stats_by_variety(df)
    if isinstance(stats.index, pd.Index) and stats.index.name == "variety":
        stats = stats.reset_index()

    required = {"variety", "count", "mean"}
    if not required.issubset(stats.columns):
        raise PipelineError("A agregacao nao retornou o contrato esperado.")

    summary = (
        stats[["variety", "count", "mean"]]
        .rename(columns={"count": "wine_count", "mean": "avg_rating"})
        .sort_values(["wine_count", "variety"], ascending=[False, True])
        .reset_index(drop=True)
    )

    if int(summary["wine_count"].sum()) != len(df):
        raise PipelineError("A soma de wine_count nao conserva as linhas limpas.")
    if summary["variety"].duplicated().any():
        raise PipelineError("Existem variedades duplicadas no resumo.")
    if not np.isfinite(summary["avg_rating"].to_numpy(dtype=float)).all():
        raise PipelineError("Existem medias infinitas ou invalidas.")

    return summary


def escape_markdown_cell(value: object) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def write_outputs(
    summary: pd.DataFrame,
    rows_read: int,
    ratings_removed: int,
    unknown_count: int,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    lines = [
        "# Resumo ETL de vinhos",
        "",
        f"- Linhas lidas: {rows_read}",
        f"- Linhas apos limpeza: {rows_read - ratings_removed}",
        f"- Ratings removidos: {ratings_removed}",
        f"- Variedades preenchidas com Unknown: {unknown_count}",
        "",
        "| variety | wine_count | avg_rating |",
        "|---|---:|---:|",
    ]

    for row in summary.itertuples(index=False):
        cells = (
            escape_markdown_cell(row.variety),
            str(row.wine_count),
            f"{row.avg_rating:.2f}",
        )
        lines.append("| " + " | ".join(cells) + " |")

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.is_file():
        raise PipelineError(f"O arquivo de entrada nao existe: {path}")

    df = load_wines(str(path))
    validate_source(df)

    rows_read = len(df)
    print(f"Linhas lidas: {rows_read}")
    print("Relatorio inicial de nulos:")
    print(missing_values_report(df).to_string())

    cleaned = clean_ratings(df)
    ratings_removed = rows_read - len(cleaned)
    print(f"Ratings removidos: {ratings_removed}")

    cleaned, unknown_count = normalize_variety(cleaned)
    print(f"Variedades preenchidas com Unknown: {unknown_count}")

    validate_result(cleaned)
    print("Relatorio final de nulos:")
    print(missing_values_report(cleaned).to_string())

    summary = build_summary(cleaned)
    write_outputs(summary, rows_read, ratings_removed, unknown_count)
    return summary


def main() -> int:
    args = parse_args()
    remove_old_outputs()

    try:
        run(args.input)
    except PipelineError as exc:
        print(f"Erro no pipeline: {exc}", file=sys.stderr)
        return 1
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"Erro ao processar a entrada: {exc}", file=sys.stderr)
        return 1

    print(f"Saidas: {SUMMARY_CSV}, {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
