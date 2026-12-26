"""The long look, for small changes"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("checks", sa.Column("news_long", sa.Float(), nullable=True))
    op.add_column("deployments", sa.Column("reference_labels", sa.JSON(), nullable=True))
    op.add_column("deployments", sa.Column("reference_until", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("deployments", "reference_until")
    op.drop_column("deployments", "reference_labels")
    op.drop_column("checks", "news_long")
