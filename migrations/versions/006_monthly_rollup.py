"""Monthly rollup table for ledger retention.

Old per-request ledger rows are folded into one row per tenant, month, provider and model
before they are deleted, so totals survive while the ledger stops growing without bound.

Revision ID: 006
Revises: 005
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "006"
down_revision = "005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "accounting_monthly_rollup",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("month", sa.Date(), nullable=False),
        sa.Column("provider", sa.String(100), nullable=False, server_default=""),
        sa.Column("model_id", sa.String(255), nullable=False, server_default=""),
        sa.Column("requests", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Numeric(14, 8), nullable=False, server_default="0"),
        sa.Column("unknown_cost_requests", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("cache_hits", sa.BigInteger(), nullable=False, server_default="0"),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.tenant_id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("tenant_id", "month", "provider", "model_id"),
    )


def downgrade() -> None:
    op.drop_table("accounting_monthly_rollup")
