"""Store a per-tenant model route order.

Each entry is a route key "provider:model", for example "groq:openai/gpt-oss-120b".
Empty array means the tenant uses the gateway's global fallback chain, so existing
tenants keep today's behaviour.

Revision ID: 004
Revises: 003
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "tenants",
        sa.Column(
            "route_order",
            postgresql.ARRAY(sa.String(255)),
            nullable=False,
            server_default="{}",
        ),
    )


def downgrade() -> None:
    op.drop_column("tenants", "route_order")
