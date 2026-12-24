"""Добавить индекс для фильтрации истории по цели прогноза."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_predictions_target_id", "predictions", ["target", "id"])


def downgrade() -> None:
    op.drop_index("ix_predictions_target_id", table_name="predictions")
