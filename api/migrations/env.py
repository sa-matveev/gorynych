from alembic import context
from sqlalchemy import Connection, text

from database import Base, create_database_engine, get_database_url


def migrate(connection: Connection) -> None:
    # Сериализуем обновление схемы при одновременном запуске процессов.
    if connection.dialect.name == "sqlite":
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    elif connection.dialect.name == "postgresql":
        connection.execute(text("SELECT pg_advisory_xact_lock(hashtext('gorynych_api_alembic'))"))

    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(url=str(get_database_url()), target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    connection = context.config.attributes.get("connection")
    if connection is None:
        engine = create_database_engine()
        try:
            with engine.begin() as new_connection:
                migrate(new_connection)
        finally:
            engine.dispose()
    else:
        migrate(connection)
