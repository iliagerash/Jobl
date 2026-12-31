"""drop the old vectors of jobs

Revision ID: d2f3a4b5c6e7
Revises: c1e2f3a4b5d6
Create Date: 2026-12-31

Run it after the new code is pulled (the old sync names the column). It is quick, but the disk space
only comes back with VACUUM FULL jobs. The downgrade brings back the empty column, not the vectors.
"""

from alembic import op

revision = "d2f3a4b5c6e7"
down_revision = "c1e2f3a4b5d6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")  # behind a long query: fail and run again, don't block the others
    op.execute("ALTER TABLE jobs DROP COLUMN IF EXISTS embedding")


def downgrade() -> None:
    op.execute("ALTER TABLE jobs ADD COLUMN embedding vector(1024)")
