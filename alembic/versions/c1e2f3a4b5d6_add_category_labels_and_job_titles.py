"""add category_labels and job_titles

Revision ID: c1e2f3a4b5d6
Revises: b7d8e9f0a1c2
Create Date: 2026-12-30

category_labels: the ads the categorisers are trained and tested on (DEV_PLAN.md D6-D9), one row per ad.
The ad's text is stored because ads are deleted from jobs. job_titles: the shared list of job titles
(D11), one row per title and language; it keeps the ids of keywords.canonical_id. keywords stays as it is.
"""

from alembic import op

revision = "c1e2f3a4b5d6"
down_revision = "b7d8e9f0a1c2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE category_labels (
          id BIGSERIAL PRIMARY KEY,
          job_id BIGINT NOT NULL UNIQUE,        -- jobs.id; no foreign key, the ad may be deleted
          dedupe_key BYTEA NOT NULL UNIQUE,     -- title and employer: one ad each, so no test ad is trained on
          language_code CHAR(2) NOT NULL,
          country_code CHAR(2),
          site VARCHAR(100) NOT NULL DEFAULT '',
          source_label VARCHAR(255),            -- the category name the source gave
          source_category_id SMALLINT,          -- that name through category_map
          title TEXT NOT NULL,
          company TEXT NOT NULL DEFAULT '',
          text TEXT NOT NULL,                   -- plain text, without email addresses and phone numbers
          split VARCHAR(5) NOT NULL CHECK (split IN ('train', 'test')),
          picked VARCHAR(20) NOT NULL,          -- why this ad: random, rare, salaryindex, linkedin, source, earlier
          labels JSONB NOT NULL DEFAULT '{}',   -- {"haiku": {"category": 15, "second": 8, "rules": 1}, "opus": …}
          category_id SMALLINT CHECK (category_id BETWEEN 1 AND 22),  -- the label used; null when Opus and Sonnet disagree
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX idx_category_labels_split ON category_labels (split, language_code, country_code)")
    op.execute("""
        CREATE TABLE job_titles (
          id BIGSERIAL PRIMARY KEY,
          title_id BIGINT NOT NULL,             -- the same job in every language; up to 1391 these are keywords.canonical_id
          language_code CHAR(2) NOT NULL,
          country_code CHAR(2),                 -- only where the wording differs (French in Canada and in France)
          category_id SMALLINT NOT NULL,
          title VARCHAR(255) NOT NULL,          -- the one shown and stored by the boards
          title_masculine VARCHAR(255),
          title_feminine VARCHAR(255),
          other_names TEXT[] NOT NULL DEFAULT '{}',
          embedding vector(1024),
          CONSTRAINT uq_job_titles_id_lang UNIQUE NULLS NOT DISTINCT (title_id, language_code, country_code),
          CONSTRAINT uq_job_titles_title UNIQUE NULLS NOT DISTINCT (title, language_code, country_code, category_id)
        )
    """)
    op.execute("CREATE INDEX idx_job_titles_lang_cat ON job_titles (language_code, category_id)")


def downgrade() -> None:
    op.execute("DROP TABLE job_titles")
    op.execute("DROP TABLE category_labels")
