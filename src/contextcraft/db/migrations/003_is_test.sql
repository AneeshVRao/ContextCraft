-- Chunks from test files, down-weighted in hybrid search (models.is_test_path).
-- Rows indexed before this column read FALSE until the next full index rewrites them.
ALTER TABLE code_chunks ADD COLUMN IF NOT EXISTS is_test BOOLEAN NOT NULL DEFAULT FALSE;
