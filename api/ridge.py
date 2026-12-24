from collections.abc import Mapping
from math import fsum, isfinite, isnan
from pathlib import Path

import numpy as np

from ridge_features import calculate_features
from schemas import RawSeries, RidgeCleanArtifact, RidgePreprocessing


def load_model(path: Path) -> RidgeCleanArtifact | None:
    try:
        artifact = path.read_bytes()
    except FileNotFoundError:
        return None
    return RidgeCleanArtifact.model_validate_json(artifact)


def prepare_series(series: RawSeries, preprocessing: RidgePreprocessing) -> dict[str, float]:
    numeric, categorical = calculate_features(series, [feature.name for feature in preprocessing.numeric])
    features = {}
    for feature in preprocessing.numeric:
        value = numeric[feature.name]
        if isnan(value):
            value = feature.fill
        # В ноутбуке масштабирование завершается приведением к float32.
        features[feature.name] = float(np.float32((value - feature.mean) / feature.scale))

    for name in preprocessing.indicators:
        features[f"missing__{name}"] = float(isnan(numeric[name]))

    for feature in preprocessing.categorical:
        value = categorical[feature.name]
        for category, name in zip(feature.values, feature.feature_names, strict=True):
            features[name] = float(category == value)
    return features


def predict(model: RidgeCleanArtifact, features: Mapping[str, float]) -> float:
    expected = set(model.feature_names)
    missing = sorted(expected - features.keys())
    extra = sorted(features.keys() - expected)
    if missing or extra:
        raise ValueError(f"Отсутствующие признаки {missing}. Лишние признаки {extra}.")

    try:
        prediction = fsum(
            features[name] * weight
            for name, weight in zip(model.feature_names, model.weights, strict=True)
        ) + model.intercept
    except (OverflowError, ValueError) as error:
        raise ValueError("Значения признаков слишком велики для расчёта прогноза.") from error
    if not isfinite(prediction):
        raise ValueError("Значения признаков слишком велики для расчёта прогноза.")
    return prediction
