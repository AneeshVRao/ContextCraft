-- Which embedding model and text format produced a repository's vectors.
-- NULL (indexes made before this column) is treated as unknown: the next index re-embeds.
ALTER TABLE repositories ADD COLUMN IF NOT EXISTS embedding_fingerprint TEXT;
