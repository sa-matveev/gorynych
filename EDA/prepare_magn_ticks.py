import zipfile
import gzip
import pandas as pd

from IPython.display import display


def prepare_magn_ticks(zip_path, start_date, end_date):

    # ==================================================
    # 1. Настройки
    # ==================================================

    columns = [
        "TRADE_TS",
        "TICKER_CC",
        "DIRECTION",
        "PRICE",
        "QUANTITY",
        "TRADE_SOURCE"
    ]

    all_columns = [
        "TRADE_TS",
        "TICKER_CC",
        "DIRECTION",
        "PRICE",
        "QUANTITY",
        "TRADE_SOURCE",
        "INSTRUMENT_UID"
    ]

    # ==================================================
    # 2. Чтение дневных архивов из ZIP
    # ==================================================

    parts = []

    with zipfile.ZipFile(zip_path) as archive:

        files = sorted([
            name
            for name in archive.namelist()
            if name.endswith(".csv.gz")
            and "MAGN_TQBR_trades_" in name
            and start_date <= name.split("_trades_")[-1][:10] <= end_date
        ])

        print(f"Найдено дневных архивов: {len(files)}")

        for i, filename in enumerate(files, start=1):

            with archive.open(filename) as compressed:
                with gzip.GzipFile(fileobj=compressed) as csv_file:

                    # Проверяем первую строку
                    first_line = csv_file.readline().decode(
                        "utf-8-sig"
                    ).strip()

                    # Возвращаемся к началу файла
                    csv_file.seek(0)

                    if first_line.startswith("TRADE_TS,"):

                        # CSV с заголовком
                        df = pd.read_csv(
                            csv_file,
                            usecols=columns
                        )

                    elif (
                        first_line[:4].isdigit()
                        and len(first_line.split(",")) == 7
                    ):

                        # CSV без заголовка
                        print(f"Восстанавливаем заголовок: {filename}")

                        df = pd.read_csv(
                            csv_file,
                            header=None,
                            names=all_columns,
                            usecols=columns
                        )

                    else:
                        raise ValueError(
                            f"Неизвестный формат файла: {filename}\n"
                            f"Первая строка: {first_line[:200]}"
                        )

            # Только биржевые сделки MAGN
            df = df[
                (df["TICKER_CC"] == "MAGN_TQBR") &
                (df["TRADE_SOURCE"] == "EXCHANGE")
            ].copy()

            parts.append(df)

            if i % 20 == 0:
                print(f"Прочитано {i} из {len(files)} архивов")

    if not parts:
        raise ValueError("Не найдены сделки за выбранный период")

    # ==================================================
    # 3. Объединение и очистка
    # ==================================================

    ticks = pd.concat(parts, ignore_index=True)

    del parts

    # Временные метки Т-Банка хранятся в UTC
    ticks["TRADE_TS"] = pd.to_datetime(
        ticks["TRADE_TS"],
        utc=True,
        errors="coerce"
    )

    # Приводим числовые поля к корректному типу
    ticks["PRICE"] = pd.to_numeric(
        ticks["PRICE"], errors="coerce"
    )

    ticks["QUANTITY"] = pd.to_numeric(
        ticks["QUANTITY"], errors="coerce"
    )

    # Удаляем некорректные записи
    ticks = ticks.dropna(
        subset=["TRADE_TS", "PRICE", "QUANTITY"]
    )

    ticks = ticks[
        (ticks["PRICE"] > 0) &
        (ticks["QUANTITY"] > 0)
    ].copy()

    # Сортировка по времени сделки
    ticks = (
        ticks.sort_values("TRADE_TS", kind="stable")
        .reset_index(drop=True)
    )

    # ==================================================
    # 4. Проверка результата
    # ==================================================

    print("\nКоличество сделок:", f"{len(ticks):,}")

    print(
        "Первое наблюдение:",
        ticks["TRADE_TS"].min()
    )

    print(
        "Последнее наблюдение:",
        ticks["TRADE_TS"].max()
    )

    print(
        "Количество торговых дат:",
        ticks["TRADE_TS"]
        .dt.tz_convert("Europe/Moscow")
        .dt.date.nunique()
    )

    print("\nТипы сделок:")
    print(ticks["TRADE_SOURCE"].value_counts())

    print("\nПервые строки:")
    display(ticks.head())

    print(
        "\nПамять:",
        f"{ticks.memory_usage(deep=True).sum() / 1024**2:.1f} MB"
    )

    print("\nНаправления сделок:")
    print(ticks["DIRECTION"].value_counts(dropna=False))

    print("\nДоля направлений сделок, %:")
    print(
        ticks["DIRECTION"]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )

    # Проверка корректности направлений сделок
    invalid_direction = ~ticks["DIRECTION"].isin(["BUY", "SELL"])

    print(
        "\nКоличество некорректных направлений:",
        invalid_direction.sum()
    )

    return ticks