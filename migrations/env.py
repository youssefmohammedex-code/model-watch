"""Run by Alembic. The address of the database comes from modelwatch/__main__.py, or from the settings."""

from alembic import context
from sqlalchemy import pool

from modelwatch.db import Base, connect
from modelwatch.settings import Settings

url = context.config.attributes.get("url") or Settings().url
engine = connect(url, poolclass=pool.NullPool)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True,
                      render_as_batch=connection.dialect.name == "sqlite")
    with context.begin_transaction():
        context.run_migrations()
