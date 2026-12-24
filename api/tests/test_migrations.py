from pathlib import Path

from sqlalchemy import URL, inspect, text

from database import create_database_engine, upgrade_database


def test_upgrade_adopts_the_old_database_and_keeps_the_history(tmp_path: Path):
    url = URL.create("sqlite", database=str(tmp_path / "legacy.sqlite3"))
    engine = create_database_engine(url)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE predictions (id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT, "
                "target VARCHAR(32) NOT NULL, prediction FLOAT NOT NULL, created_at DATETIME NOT NULL)"
            )
            connection.execute(
                text(
                    "INSERT INTO predictions (id, target, prediction, created_at) "
                    "VALUES (7, 'target_return_1m', 0.03125, '2026-12-23 12:40:33')"
                )
            )

        upgrade_database(engine)
        upgrade_database(engine)

        with engine.connect() as connection:
            row = connection.execute(text("SELECT id, target, prediction FROM predictions")).one()
            assert tuple(row) == (7, "target_return_1m", 0.03125)
            assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "0002"
            indexes = inspect(connection).get_indexes("predictions")
            assert {index["name"] for index in indexes} == {"ix_predictions_target_id"}
    finally:
        engine.dispose()
