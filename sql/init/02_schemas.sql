-- Medallion layers. Runs once, in the warehouse database, when the container is first created.
CREATE SCHEMA IF NOT EXISTS bronze;   -- raw files exactly as received, plus load metadata (append-only)
CREATE SCHEMA IF NOT EXISTS silver;   -- cleaned, typed, de-duplicated, with data-quality flags
CREATE SCHEMA IF NOT EXISTS gold;     -- business-ready: features, scores, actions and dashboard marts
COMMENT ON SCHEMA bronze IS 'Raw data as received, never edited';
COMMENT ON SCHEMA silver IS 'Cleaned and validated';
COMMENT ON SCHEMA gold   IS 'Business-ready tables used by the model and the app';
