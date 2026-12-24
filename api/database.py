from datetime import UTC, datetime
from os import getenv
from pathlib import Path
from threading import Lock

from alembic import command
from alembic.config import Config
from sqlalchemy import DateTime, Engine, Index, String, URL, create_engine, delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DATABASE_PATH = Path(__file__).resolve().with_name("predictions.sqlite3")
ALEMBIC_INI = Path(__file__).resolve().with_name("alembic.ini")
migration_lock = Lock()


def get_database_url() -> str | URL:
    return getenv("DATABASE_URL") or URL.create("sqlite", database=str(DATABASE_PATH))


def create_database_engine(url: str | URL | None = None) -> Engine:
    return create_engine(url if url is not None else get_database_url(), pool_pre_ping=True)


def upgrade_database(engine: Engine) -> None:
    config = Config(str(ALEMBIC_INI))
    with migration_lock, engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_target_id", "target", "id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    target: Mapped[str] = mapped_column(String(32))
    prediction: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def database_is_available(session: Session) -> bool:
    try:
        session.execute(select(1))
    except SQLAlchemyError:
        return False
    return True


def save_prediction(session: Session, target: str, value: float) -> None:
    session.add(Prediction(target=target, prediction=value, created_at=datetime.now(UTC)))
    session.commit()


def list_predictions(
    session: Session, *, target: str | None, limit: int, offset: int
) -> list[Prediction]:
    query = select(Prediction)
    if target is not None:
        query = query.where(Prediction.target == target)
    query = query.order_by(Prediction.id.desc()).offset(offset).limit(limit)
    return list(session.scalars(query))


def remove_prediction(session: Session, prediction_id: int) -> bool:
    statement = delete(Prediction).where(Prediction.id == prediction_id).returning(Prediction.id)
    if session.scalar(statement) is None:
        return False
    session.commit()
    return True
