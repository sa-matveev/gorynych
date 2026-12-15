
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import json
import gc
import hashlib

from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.options.mode.copy_on_write = True

TIMEZONE = "Europe/Moscow"

FEATURE_BATCH_SIZE = 32
ROW_BATCH_SIZE = 4096

MISSING_INDICATOR_THRESHOLD = 0.5

EVENT_FEATURE_COLUMNS = [
    "overnight_return",
    "intersession_return",
    "intrasession_gap_return",
    "unknown_gap_return"
]


def get_target_end_times(target_col):
    """
    Возвращает моменты доступности целевой переменной
    для всех наблюдений датасета.
    """

    if target_col not in target_columns:
        raise ValueError(f"Неизвестная цель: {target_col}")

    # Извлекаем горизонт прогнозирования
    suffix = target_col.rsplit("_", 1)[-1]

    # Минутные горизонты
    if suffix.endswith("m"):

        horizon = int(suffix[:-1])

        return forecast_times + pd.Timedelta(
            minutes=horizon
        )

    # Дневные горизонты
    horizon = 0 if suffix == "eod" else int(suffix[:-1])

    # Получаем время закрытия будущих торговых дней
    future_close_times = (
        daily_close_info["close_available_at"]
        .shift(-horizon)
    )

    # Сопоставляем время закрытия каждому минутному бару
    target_end_times = pd.DatetimeIndex(
        future_close_times.array.take(day_positions)
    )

    return target_end_times


def get_purged_fold_indices(fold, target_col):
    """
    Возвращает позиции допустимых наблюдений
    Train и Validation для конкретной цели.
    """

    end_times = get_target_end_times(target_col)

    y = development_targets[target_col]

    train_start = fold["train_start_pos"]
    train_end = fold["train_end_pos"]

    val_start = fold["val_start_pos"]
    val_end = fold["val_end_pos"]

    # Границы выборок
    train_cutoff = minute_index[val_start].normalize()
    val_cutoff = minute_index[val_end].normalize()

    # Наличие целевых значений
    train_target_valid = (
        y.iloc[train_start:train_end]
        .notna().to_numpy()
    )

    val_target_valid = (
        y.iloc[val_start:val_end]
        .notna().to_numpy()
    )

    # Проверяем окончание целевых горизонтов
    train_time_valid = (
        end_times[train_start:train_end]
        < train_cutoff
    )

    val_time_valid = (
        end_times[val_start:val_end]
        < val_cutoff
    )

    # Объединяем условия
    train_valid = train_target_valid & train_time_valid

    val_valid = val_target_valid & val_time_valid

    # Получаем позиции строк исходного датасета
    train_idx = np.flatnonzero(train_valid) + train_start

    val_idx = np.flatnonzero(val_valid) + val_start

    return train_idx, val_idx


def get_final_train_indices(target_col):
    """
    Возвращает позиции наблюдений Development,
    допустимых для финального обучения модели.
    """

    end_times = get_target_end_times(target_col)

    y = development_targets[target_col]

    # Начало тестового периода
    test_cutoff = test_index[0].normalize()

    # Наличие целевых значений
    target_valid = y.notna().to_numpy()

    # Цель должна быть известна до начала Test
    time_valid = (
        end_times[:len(development_index)]
        < test_cutoff
    )

    valid = target_valid & time_valid

    return np.flatnonzero(valid)


def load_selected_features(columns, row_indices):
    """
    Загружает выбранные признаки
    для заданных позиций строк датасета.
    """

    row_indices = np.asarray(row_indices, dtype="int64")

    assert len(row_indices) > 0
    assert (np.diff(row_indices) > 0).all()
    assert row_indices[0] >= 0
    assert row_indices[-1] < len(minute_index)
    assert set(columns).issubset(feature_columns)

    chunks = []

    for group_id in range(dataset_file.num_row_groups):

        group_start = row_group_offsets[group_id]
        group_end = row_group_offsets[group_id + 1]

        # Определяем необходимые строки внутри группы
        left = row_indices.searchsorted(group_start)
        right = row_indices.searchsorted(group_end)

        if left == right:
            continue

        local_indices = (
            row_indices[left:right] - group_start
        )

        # Загружаем только выбранные столбцы
        chunk = dataset_file.read_row_group(
            group_id,
            columns=["ts_msk"] + columns
        )

        # Оставляем только необходимые строки
        chunk = chunk.take(pa.array(local_indices))

        chunks.append(chunk.to_pandas())

    result = pd.concat(
        chunks,
        verify_integrity=True
    )

    assert result.index.equals(minute_index[row_indices])

    return result


def diagnose_numeric_features(
    row_indices,
    columns,
    batch_size=FEATURE_BATCH_SIZE
):
    results = []

    for start in range(0, len(columns), batch_size):

        batch_columns = columns[start:start + batch_size]

        # Загружаем группу признаков
        X_batch = load_selected_features(
            batch_columns,
            row_indices
        )

        for col in batch_columns:

            values = X_batch[col]

            n_valid = values.notna().sum()
            n_missing = values.isna().sum()

            min_value = values.min()
            max_value = values.max()

            results.append({
                "feature": col,
                "dtype": str(values.dtype),
                "valid_count": n_valid,
                "missing_count": n_missing,
                "missing_pct": n_missing / len(values) * 100,
                "inf_count": np.isinf(values).sum(),
                "all_missing": n_valid == 0,
                "is_constant": (
                    n_valid > 0
                    and min_value == max_value
                ),
                "min": min_value,
                "max": max_value
            })

        print(
            f"Проверено признаков: "
            f"{min(start + batch_size, len(columns))}"
            f" / {len(columns)}"
        )

        del X_batch, values

        gc.collect()

    return pd.DataFrame(results).set_index("feature")


def select_informative_numeric_features(feature_quality):

    # Константные признаки без пропусков
    constant_without_missing = (
        feature_quality["is_constant"]
        & feature_quality["missing_count"].eq(0)
    )

    # Полностью пустые или константные без пропусков
    drop_mask = (
        feature_quality["all_missing"]
        | constant_without_missing
    )

    selected_columns = (
        feature_quality.index[~drop_mask].tolist()
    )

    dropped_columns = (
        feature_quality.index[drop_mask].tolist()
    )

    return selected_columns, dropped_columns


def find_duplicate_features(
    row_indices,
    columns,
    batch_size=FEATURE_BATCH_SIZE
):
    hash_groups = {}

    # Этап 1. Рассчитываем хеши столбцов
    for start in range(0, len(columns), batch_size):

        batch_columns = columns[start:start + batch_size]

        X_batch = load_selected_features(
            batch_columns,
            row_indices
        )

        for col in batch_columns:

            values = X_batch[col].to_numpy(
                dtype="float64",
                copy=True
            )

            # Унифицируем представление NaN и нулей
            values[np.isnan(values)] = np.nan
            values[values == 0] = 0.0

            # Рассчитываем хеш столбца
            feature_hash = hashlib.blake2b(
                values.tobytes(),
                digest_size=16
            ).hexdigest()

            hash_groups.setdefault(
                feature_hash, []
            ).append(col)

        print(
            f"Проверено признаков: "
            f"{min(start + batch_size, len(columns))}"
            f" / {len(columns)}"
        )

        del X_batch, values
        gc.collect()

    # Этап 2. Проверяем совпадения напрямую
    duplicate_pairs = []

    for group in hash_groups.values():

        if len(group) < 2:
            continue

        representatives = []

        for candidate in group:

            matched = False

            for original in representatives:

                X_pair = load_selected_features(
                    [original, candidate],
                    row_indices
                )

                # Проверяем исходные значения,
                # включая расположение пропусков
                identical = (
                    X_pair[original].astype(object)
                    .equals(
                        X_pair[candidate].astype(object)
                    )
                )

                del X_pair

                if identical:

                    duplicate_pairs.append({
                        "original": original,
                        "duplicate": candidate
                    })

                    matched = True
                    break

            if not matched:
                representatives.append(candidate)

    return pd.DataFrame(
        duplicate_pairs,
        columns=["original", "duplicate"]
    )


def fit_numeric_imputer(X_train):

    # Рассчитываем медианы исключительно на Train
    fill_values = X_train.median()

    # Рассчитываем долю пропусков
    missing_ratio = X_train.isna().mean()

    # Определяем константные признаки
    is_constant = X_train.min().eq(X_train.max())

    # Определяем присутствующие событийные признаки
    event_columns = [
        col for col in EVENT_FEATURE_COLUMNS
        if col in X_train.columns
    ]

    # Для событийных признаков используем ноль
    fill_values.loc[event_columns] = 0.0

    # Определяем признаки для индикаторов пропусков
    indicator_mask = (
        missing_ratio.gt(0)
        & (
            missing_ratio.gt(MISSING_INDICATOR_THRESHOLD)
            | is_constant
        )
    )

    # Для событийных признаков индикатор обязателен
    indicator_mask.loc[event_columns] = True

    indicator_columns = (
        X_train.columns[indicator_mask].tolist()
    )

    assert fill_values.notna().all()

    return fill_values, indicator_columns


def transform_numeric_features(
    X,
    fill_values,
    indicator_columns
):

    assert X.columns.equals(fill_values.index)

    # Создаём индикаторы до заполнения пропусков
    missing_indicators = (
        X[indicator_columns]
        .isna()
        .astype("uint8")
        .add_prefix("missing__")
    )

    # Заполняем пропуски значениями,
    # определёнными на Train
    X_filled = X.fillna(fill_values)

    # Объединяем признаки и индикаторы
    X_transformed = pd.concat(
        [X_filled, missing_indicators],
        axis=1,
        copy=False,
        verify_integrity=True
    )

    return X_transformed


def fit_categorical_encoder(X_train):

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32
    )

    encoder.fit(
        X_train.astype("string").fillna("__missing__")
    )

    return encoder


def transform_categorical_features(X, encoder):

    encoded_values = encoder.transform(
        X.astype("string").fillna("__missing__")
    )

    encoded_columns = encoder.get_feature_names_out(
        X.columns
    )

    return pd.DataFrame(
        encoded_values,
        index=X.index,
        columns=encoded_columns
    )


def fit_numeric_scaler(X_train, columns):

    scaler = StandardScaler()

    scaler.fit(X_train[columns])

    return scaler


def transform_scaled_features(X, scaler, columns):

    # Масштабируем выбранные числовые признаки
    scaled_values = scaler.transform(X[columns])

    X_scaled = pd.DataFrame(
        scaled_values,
        index=X.index,
        columns=columns
    )

    # Сохраняем бинарные индикаторы без изменений
    remaining_columns = [
        col for col in X.columns
        if col not in columns
    ]

    X_transformed = pd.concat(
        [
            X_scaled,
            X[remaining_columns]
        ],
        axis=1,
        copy=False,
        verify_integrity=True
    )

    return X_transformed[X.columns]


def transform_features(X, preprocessor):

    # Получаем списки признаков
    numeric_columns = preprocessor["numeric_columns"]
    categorical_columns = preprocessor["categorical_columns"]

    # Разделяем признаки по типам
    X_numeric = X[numeric_columns]
    X_categorical = X[categorical_columns]

    # Заполняем пропуски и создаём индикаторы
    X_numeric = transform_numeric_features(
        X_numeric,
        preprocessor["fill_values"],
        preprocessor["indicator_columns"]
    )

    # Масштабируем только исходные числовые признаки
    X_scaled = (
        X_numeric[numeric_columns]
        - preprocessor["means"]
    ) / preprocessor["scales"]

    # Извлекаем бинарные индикаторы
    indicator_names = [
        f"missing__{col}"
        for col in preprocessor["indicator_columns"]
    ]

    X_indicators = X_numeric[indicator_names]

    # Кодируем категориальные признаки
    X_encoded = transform_categorical_features(
        X_categorical,
        preprocessor["categorical_encoder"]
    )

    # Объединяем результаты
    X_transformed = pd.concat(
        [
            X_scaled,
            X_indicators,
            X_encoded
        ],
        axis=1,
        copy=False,
        verify_integrity=True
    )

    # Приводим все признаки к единому типу
    return X_transformed.astype("float32")


def fit_preprocessor(
    train_indices,
    batch_size=FEATURE_BATCH_SIZE
):

    train_indices = np.asarray(train_indices, dtype="int64")

    assert len(train_indices) > 0
    assert train_indices.min() >= 0
    assert train_indices.max() < len(development_index)

    # 1. Диагностика числовых признаков
    print("Этап 1. Диагностика признаков")

    quality = diagnose_numeric_features(
        train_indices,
        numeric_feature_columns,
        batch_size
    )

    assert quality["inf_count"].sum() == 0

    # 2. Исключение неинформативных признаков
    selected_columns, dropped_columns = (
        select_informative_numeric_features(quality)
    )

    # 3. Поиск дублирующих признаков
    print("\nЭтап 2. Поиск дубликатов")

    duplicates = find_duplicate_features(
        train_indices,
        selected_columns,
        batch_size
    )

    duplicate_columns = duplicates["duplicate"].tolist()

    selected_columns = [
        col for col in selected_columns
        if col not in duplicate_columns
    ]

    dropped_columns.extend(duplicate_columns)

    # 4. Подготовка параметров числовой предобработки
    fill_values_parts = []
    mean_parts = []
    scale_parts = []
    all_indicator_columns = []

    print("\nЭтап 3. Imputer и StandardScaler")

    for start in range(0, len(selected_columns), batch_size):

        batch_columns = selected_columns[
            start:start + batch_size
        ]

        X_batch = load_selected_features(
            batch_columns,
            train_indices
        )

        # Обучаем Imputer
        batch_fill_values, batch_indicators = (
            fit_numeric_imputer(X_batch)
        )

        # Заполняем пропуски
        X_filled = transform_numeric_features(
            X_batch,
            batch_fill_values,
            batch_indicators
        )

        # Обучаем Scaler
        scaler = fit_numeric_scaler(
            X_filled,
            batch_columns
        )

        # Сохраняем параметры
        fill_values_parts.append(batch_fill_values)

        all_indicator_columns.extend(batch_indicators)

        mean_parts.append(
            pd.Series(scaler.mean_, index=batch_columns)
        )

        scale_parts.append(
            pd.Series(scaler.scale_, index=batch_columns)
        )

        print(
            f"Обработано: "
            f"{min(start + batch_size, len(selected_columns))}"
            f" / {len(selected_columns)}"
        )

        del X_batch, X_filled, scaler

        gc.collect()

    # 5. Обучаем категориальный Encoder
    print("\nЭтап 4. OneHotEncoder")

    X_categorical = load_selected_features(
        categorical_feature_columns,
        train_indices
    )

    encoder = fit_categorical_encoder(X_categorical)

    del X_categorical

    # 6. Собираем параметры в единый словарь
    fitted_preprocessor = {
        "numeric_columns": selected_columns,
        "categorical_columns": categorical_feature_columns.copy(),
        "dropped_columns": dropped_columns,

        "fill_values": pd.concat(
            fill_values_parts,
            verify_integrity=True
        ),

        "indicator_columns": all_indicator_columns,

        "means": pd.concat(
            mean_parts,
            verify_integrity=True
        ),

        "scales": pd.concat(
            scale_parts,
            verify_integrity=True
        ),

        "categorical_encoder": encoder
    }

    return fitted_preprocessor


def iter_prepared_batches(
    row_indices,
    target_col,
    preprocessor,
    batch_size=ROW_BATCH_SIZE
):
    """
    Последовательно загружает и преобразует данные,
    возвращая батчи признаков X и целевых значений y.
    """

    row_indices = np.asarray(row_indices, dtype="int64")

    assert len(row_indices) > 0
    assert (np.diff(row_indices) > 0).all()
    assert row_indices[0] >= 0
    assert row_indices[-1] < len(development_index)
    assert batch_size > 0

    # Определяем необходимые признаки
    columns = (
        preprocessor["numeric_columns"]
        + preprocessor["categorical_columns"]
    )

    # Целевая переменная
    y = development_targets[target_col]

    for group_id in range(dataset_file.num_row_groups):

        group_start = row_group_offsets[group_id]
        group_end = row_group_offsets[group_id + 1]

        # Определяем необходимые строки группы
        left = row_indices.searchsorted(group_start)
        right = row_indices.searchsorted(group_end)

        if left == right:
            continue

        group_indices = row_indices[left:right]

        # Загружаем группу Parquet один раз
        arrow_group = dataset_file.read_row_group(
            group_id,
            columns=["ts_msk"] + columns
        )

        # Разделяем группу на небольшие батчи
        for start in range(0, len(group_indices), batch_size):

            batch_indices = group_indices[
                start:start + batch_size
            ]

            local_indices = batch_indices - group_start

            # Извлекаем необходимые строки
            X_raw = arrow_group.take(
                pa.array(local_indices)
            ).to_pandas()

            # Применяем обученную предобработку
            X_batch = transform_features(
                X_raw,
                preprocessor
            )

            # Получаем соответствующие цели
            y_batch = y.iloc[batch_indices]

            assert X_batch.index.equals(y_batch.index)
            assert y_batch.notna().all()

            yield X_batch, y_batch

            del X_raw, X_batch, y_batch

        del arrow_group


def check_prepared_generator(
    row_indices,
    target_col,
    preprocessor,
    batch_size=ROW_BATCH_SIZE
):

    total_rows = 0
    total_batches = 0
    n_features = None

    for X_batch, y_batch in iter_prepared_batches(
        row_indices,
        target_col,
        preprocessor,
        batch_size
    ):

        n_rows = len(X_batch)

        # Ожидаемые позиции текущего батча
        expected_indices = row_indices[
            total_rows:total_rows + n_rows
        ]

        # Проверяем размер батча
        assert 0 < n_rows <= batch_size

        # Проверяем порядок и отсутствие потерь строк
        assert X_batch.index.equals(
            minute_index[expected_indices]
        )

        # Проверяем соответствие X и y
        assert X_batch.index.equals(y_batch.index)

        # Проверяем значения
        assert np.isfinite(X_batch.to_numpy()).all()
        assert np.isfinite(y_batch.to_numpy()).all()

        # Проверяем количество признаков
        if n_features is None:
            n_features = X_batch.shape[1]

        assert X_batch.shape[1] == n_features

        total_rows += n_rows
        total_batches += 1

    assert total_rows == len(row_indices)

    return {
        "expected_rows": len(row_indices),
        "processed_rows": total_rows,
        "batches": total_batches,
        "features": n_features,
        "all_checks_passed": True
    }


def initialize(prepared_dir):

    global dataset_file
    global dataset_columns, split_config
    global feature_columns, numeric_feature_columns
    global categorical_feature_columns
    global target_columns, service_columns
    global minute_index, forecast_times
    global development_index, test_index
    global development_targets
    global daily_close_info, day_positions
    global folds, test_start_pos
    global row_group_sizes, row_group_offsets

    prepared_dir = Path(prepared_dir)
    model_prep_dir = prepared_dir / "model_preparation"

    # 1. Загружаем структуру датасета
    with open(
        prepared_dir / "MAGN_dataset_1m_columns.json",
        encoding="utf-8"
    ) as file:
        dataset_columns = json.load(file)

    feature_columns = dataset_columns["feature_columns"]
    numeric_feature_columns = dataset_columns["numeric_feature_columns"]
    categorical_feature_columns = dataset_columns["categorical_feature_columns"]
    target_columns = dataset_columns["target_columns"]
    service_columns = dataset_columns["service_columns"]

    # 2. Загружаем конфигурацию выборок
    with open(
        model_prep_dir / "split_config.json",
        encoding="utf-8"
    ) as file:
        split_config = json.load(file)

    folds = split_config["folds"]
    test_start_pos = split_config["test_start_pos"]

    # 3. Открываем датасет
    dataset_file = pq.ParquetFile(
        prepared_dir / "MAGN_dataset_1m.parquet"
    )

    # 4. Загружаем временные метки
    time_table = dataset_file.read(
        columns=["ts_msk", "available_at"]
    )

    minute_index = pd.DatetimeIndex(
        time_table["ts_msk"].to_pandas(),
        name="ts_msk"
    )

    forecast_times = pd.DatetimeIndex(
        time_table["available_at"].to_pandas()
    )

    del time_table

    assert len(minute_index) == split_config["n_samples"]
    assert minute_index.is_unique
    assert minute_index.is_monotonic_increasing

    # 5. Восстанавливаем Development и Test
    development_index = minute_index[:test_start_pos]
    test_index = minute_index[test_start_pos:]

    # 6. Восстанавливаем календарь
    daily_close_info = pd.read_parquet(
        model_prep_dir / "daily_close_info.parquet"
    )

    day_positions = daily_close_info.index.get_indexer(
        minute_index.tz_localize(None).normalize()
    )

    assert (day_positions >= 0).all()

    # 7. Определяем позиции групп Parquet
    row_group_sizes = np.array([
        dataset_file.metadata.row_group(i).num_rows
        for i in range(dataset_file.num_row_groups)
    ])

    row_group_offsets = np.concatenate([
        [0],
        np.cumsum(row_group_sizes)
    ])

    # 8. Загружаем целевые значения Development
    target_chunks = []
    remaining = len(development_index)

    for group_id in range(dataset_file.num_row_groups):

        if remaining == 0:
            break

        chunk = dataset_file.read_row_group(
            group_id,
            columns=["ts_msk"] + target_columns
        )

        chunk = chunk.slice(
            0, min(remaining, chunk.num_rows)
        )

        target_chunks.append(chunk.to_pandas())

        remaining -= chunk.num_rows

    development_targets = pd.concat(
        target_chunks,
        verify_integrity=True
    )

    assert remaining == 0
    assert development_targets.index.equals(
        development_index
    )

    del target_chunks, chunk

    gc.collect()

    print("Модуль успешно инициализирован")
    print("Наблюдений:", len(minute_index))
    print("Development:", len(development_index))
    print("Test:", len(test_index))
    print("Фолдов:", len(folds))
    print("Входных признаков:", len(feature_columns))
    print("Целевых переменных:", len(target_columns))
