-- The one source_countries row that needs a config: americas spans several countries, so the
-- country is read from each job's city and the currency from each job. jobl-sync adds every
-- other Parser market itself (from /export/v1/all/markets), with its country and currency.

INSERT INTO source_countries (db_name, country_code, currency, config)
VALUES (
    'americas',
    NULL,
    NULL,
    '{"country_code_in_city": 1, "currency_in_job": 1}'::json
)
ON CONFLICT (db_name) DO UPDATE
SET country_code = EXCLUDED.country_code,
    currency = EXCLUDED.currency,
    config = EXCLUDED.config;
