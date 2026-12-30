"""drop the revenue prediction, the skills and the copy of resumes

Revision ID: b7d8e9f0a1c2
Revises: e1f2a3b4c5d6
Create Date: 2026-12-30

Run it after the new code is live (the old sync writes to these columns). The downgrade
brings back the empty columns and tables, not their data.
"""

from alembic import op

revision = "b7d8e9f0a1c2"
down_revision = "e1f2a3b4c5d6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")  # behind a long query: fail and run again, don't block the others
    op.execute("""
        ALTER TABLE jobs
          DROP COLUMN IF EXISTS predicted_revenue,
          DROP COLUMN IF EXISTS predicted_rps,
          DROP COLUMN IF EXISTS priority_tier,
          DROP COLUMN IF EXISTS skills
    """)
    op.execute("DROP TABLE IF EXISTS skill_labels")
    op.execute("DROP TABLE IF EXISTS skills")
    op.execute("DROP TABLE IF EXISTS resumes")
    op.execute("DROP TYPE IF EXISTS doc_type_enum")


def downgrade() -> None:
    op.execute("""
        ALTER TABLE jobs
          ADD COLUMN predicted_revenue NUMERIC(10, 6),
          ADD COLUMN predicted_rps NUMERIC(10, 6),
          ADD COLUMN priority_tier VARCHAR(10),
          ADD COLUMN skills TEXT
    """)
    op.execute("""
        CREATE TABLE skills (
          uri VARCHAR(36) PRIMARY KEY,
          preferred_label_en TEXT NOT NULL,
          skill_type VARCHAR(50)
        )
    """)
    op.execute("""
        CREATE TABLE skill_labels (
          skill_uri VARCHAR(36) REFERENCES skills (uri) ON DELETE CASCADE,
          language_code VARCHAR(10),
          label TEXT,
          PRIMARY KEY (skill_uri, language_code, label)
        )
    """)
    op.execute("CREATE INDEX idx_skill_labels_lookup ON skill_labels (language_code, label)")
    op.execute("CREATE TYPE doc_type_enum AS ENUM ('resume', 'cover_letter', 'stub', 'other')")
    op.execute("""
        CREATE TABLE resumes (
          id BIGSERIAL PRIMARY KEY,
          source_website VARCHAR(128) NOT NULL,
          external_id BIGINT NOT NULL,
          title VARCHAR(255) NOT NULL,
          description TEXT,
          city_title VARCHAR(255),
          region_title VARCHAR(255),
          country_code CHAR(2),
          salary NUMERIC(15, 2),
          salary_period VARCHAR(20),
          salary_currency CHAR(3),
          contract VARCHAR(24),
          published_at TIMESTAMPTZ,
          is_remote BOOLEAN NOT NULL DEFAULT false,
          language_code CHAR(2),
          embedding vector(1024),
          skills TEXT,
          doc_type doc_type_enum,
          CONSTRAINT uq_resumes_source_external UNIQUE (source_website, external_id)
        )
    """)
    op.execute("CREATE INDEX idx_resumes_language_code ON resumes (language_code)")
    op.execute("CREATE INDEX idx_resumes_source_published ON resumes (source_website, published_at)")
    op.execute("CREATE INDEX idx_resumes_doc_type ON resumes (doc_type)")
