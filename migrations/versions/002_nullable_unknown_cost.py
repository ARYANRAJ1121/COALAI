"""Represent unknown provider costs as NULL instead of zero.

Revision ID: 002
Revises: 001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "002"
down_revision = "001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column(
        "accounting_ledger",
        "estimated_cost_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=True,
    )
    # Prior releases wrote 0 for every unrecognized cloud model. Preserve known
    # local/free zero-cost rows; mark other tokenized usage as unpriced.
    op.execute(
        "UPDATE accounting_ledger SET estimated_cost_usd = NULL "
        "WHERE estimated_cost_usd = 0 "
        "AND lower(COALESCE(provider, '')) <> 'ollama' "
        "AND COALESCE(model_id, '') NOT LIKE '%' || chr(58) || 'free' "
        "AND input_tokens + output_tokens > 0"
    )


def downgrade() -> None:
    # Unknown prices cannot be losslessly converted to a numeric zero.
    op.execute(
        "UPDATE accounting_ledger SET estimated_cost_usd = 0 "
        "WHERE estimated_cost_usd IS NULL"
    )
    op.alter_column(
        "accounting_ledger",
        "estimated_cost_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=False,
    )
