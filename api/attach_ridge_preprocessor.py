"""Переносит сохранённые параметры предобработки Ridge Clean в JSON модели."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from schemas import RidgeCategoricalPreprocessing, RidgeCleanArtifact, RidgeNumericPreprocessing, RidgePreprocessing


def attach_preprocessor(model_path: Path, preprocessor_path: Path) -> None:
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    # Файл берётся из собственного экспорта модели и загружается только локально.
    fitted = joblib.load(preprocessor_path)
    encoder = fitted["categorical_encoder"]
    if (
        encoder.drop is not None
        or encoder.handle_unknown != "ignore"
        or encoder.min_frequency is not None
        or encoder.max_categories is not None
    ):
        raise ValueError("Ожидается OneHotEncoder из Model_Preparation с handle_unknown='ignore'.")

    columns = fitted["categorical_columns"]
    encoded_names = encoder.get_feature_names_out(columns).tolist()
    categorical = []
    offset = 0
    for column, categories in zip(columns, encoder.categories_, strict=True):
        count = len(categories)
        categorical.append(RidgeCategoricalPreprocessing(
            name=column, values=categories.tolist(), feature_names=encoded_names[offset:offset + count]
        ))
        offset += count

    preprocessing = RidgePreprocessing(
        numeric=[
            RidgeNumericPreprocessing(
                name=column,
                fill=float(fitted["fill_values"][column]),
                mean=float(fitted["means"][column]),
                scale=float(fitted["scales"][column]),
            )
            for column in fitted["numeric_columns"]
        ],
        indicators=list(fitted["indicator_columns"]),
        categorical=categorical,
    )
    artifact["preprocessing"] = preprocessing.model_dump()
    RidgeCleanArtifact.model_validate(artifact)

    with TemporaryDirectory(dir=model_path.parent) as directory:
        staged = Path(directory) / model_path.name
        formatted = json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False)
        staged.write_text(formatted + "\n", encoding="utf-8")
        staged.replace(model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocessor", type=Path, help="Свой .joblib из экспорта Ridge Clean")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("ridge_clean.json"))
    args = parser.parse_args()
    attach_preprocessor(args.model, args.preprocessor)
    print(f"Препроцессор добавлен в {args.model}")
