"""Создать таблицу прогнозов или принять таблицу предыдущей версии."""

from alembic import context, op
import sqlalchemy as sa

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def has_legacy_table() -> bool:
    if context.is_offline_mode():
        return False

    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("predictions"):
        return False

    columns = {column["name"]: column["type"] for column in inspector.get_columns("predictions")}
    expected = {"id": sa.Integer, "target": sa.String, "prediction": sa.Float, "created_at": sa.DateTime}
    primary_key = inspector.get_pk_constraint("predictions")["constrained_columns"]
    if (
        columns.keys() != expected.keys()
        or primary_key != ["id"]
        or not all(isinstance(columns[name], column_type) for name, column_type in expected.items())
    ):
        raise RuntimeError("Таблица predictions отличается от схемы предыдущей версии API.")
    return True


def upgrade() -> None:
    if has_legacy_table():
        return

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("target", sa.String(32), nullable=False),
        sa.Column("prediction", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sqlite_autoincrement=True,
    )


def downgrade() -> None:
    op.drop_table("predictions")
