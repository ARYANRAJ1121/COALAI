"""Composite index for the monthly budget query.

Every budgeted request sums one tenant's ledger rows for the current month. Separate
single-column indexes make the database pick one and filter the rest; a (tenant, time)
index lets it read only that tenant's month.

Revision ID: 005
Revises: 004
"""

from __future__ import annotations

from alembic import op

revision = "005"
down_revision = "004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_accounting_ledger_tenant_created", "accounting_ledger", ["tenant_id", "created_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_accounting_ledger_tenant_created", table_name="accounting_ledger")
