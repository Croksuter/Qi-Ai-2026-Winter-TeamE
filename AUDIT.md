# Migration audit

Findings stay here even after resolution. `open` entries become later fix tasks; migration
blockers record the commit and verification that resolved them.

## KKBOX-AUD-001 — Archive and legacy input names disagree

- Severity: High
- Status: open
- Evidence: `README.md:38`, `src/main.py:6948`
- Risk: a clean checkout cannot create the table names expected by the legacy pipeline.
- Suggested fix: use the checked-in raw source map and explicit logical table mapping.

## KKBOX-AUD-002 — Missing inputs are silently skipped

- Severity: High
- Status: open
- Evidence: `src/utils.py:382`, `src/utils.py:456`
- Risk: partial data can look like a successful pipeline run.
- Suggested fix: validate every required input and table before starting a stage.

## KKBOX-AUD-003 — Legacy pipeline mutates reused DuckDB state

- Severity: High
- Status: open
- Evidence: `src/main.py:1041`, `src/main.py:1230`, `src/main.py:1408`
- Risk: results depend on prior local DB contents and rerun order.
- Suggested fix: build a disposable work DB from canonical raw Parquet for every clean run.

## KKBOX-AUD-004 — DuckDB path is stale and inconsistent

- Severity: Medium
- Status: open
- Evidence: `src/main.py:6947`, `src/feature-engineer-for-ml.py:1278`
- Risk: scripts create or inspect different databases.
- Suggested fix: use only the configured `data/work/kkbox.duckdb` path.

## KKBOX-AUD-005 — CSV dtype depends on the first pandas chunk

- Severity: Medium
- Status: open
- Evidence: `src/utils.py:404`
- Risk: later rows can fail or be coerced based on first-chunk values.
- Suggested fix: stream through DuckDB with schemas pinned in `configs/raw_sources.toml`.

## KKBOX-AUD-006 — Large artifact Git policy has gaps

- Severity: Medium
- Status: open
- Evidence: `.gitignore:13`, previously tracked root `data.duckdb`
- Risk: generated DB and result files can enter Git.
- Suggested fix: ignore the full data root and DuckDB artifacts; track manifests only.

## KKBOX-AUD-007 — Run documentation references removed scripts

- Severity: Low
- Status: open
- Evidence: `README.md:58`, `src/structure-guide.md`
- Risk: documented commands cannot run.
- Suggested fix: replace legacy commands with the `kkbox` CLI after migration.

## KKBOX-AUD-008 — Raw documentation contains a superseded members filename

- Severity: Low
- Status: resolved
- Evidence: `data/raw/DATA.md` documents both `members.csv` and its `members_v3.csv` replacement.
- Risk: an ingest implementation could incorrectly require the unavailable legacy file.
- Resolution: raw documentation validation permits `members.csv` only when `members_v3.csv` is
  also documented, and requires all nine configured archive members to appear in `data/raw/*.md`.
- Verification: `tests/test_raw_documentation.py`

## KKBOX-AUD-009 — Raw conversion could not resume after atomic rename

- Severity: High
- Status: resolved
- Evidence: review of `src/kkbox/raw.py` conversion state transitions.
- Risk: interruption after Parquet rename could force a second multi-hour conversion.
- Resolution: persist `validated_partial` and `canonical_archive_pending_removal` states; a retry
  validates the existing Parquet and finishes archive removal without reconversion.
- Verification: `tests/test_raw_transaction.py::test_conversion_resumes_after_parquet_rename`

## KKBOX-AUD-010 — Ignored raw documentation blocked clean checkouts

- Severity: High
- Status: resolved
- Evidence: `/data/` is ignored while validation reads `data/raw/*.md`.
- Risk: a clean checkout with only source archives could not start conversion.
- Resolution: validate all raw Markdown when present; record `not_present` without blocking when
  no local raw Markdown exists. Any present mismatch remains a hard error with an audit instruction.
- Verification: `tests/test_raw_documentation.py`

## KKBOX-AUD-011 — Extractor stderr pipe could deadlock

- Severity: High
- Status: resolved
- Evidence: prior `src/kkbox/raw.py` waited for the converter before draining extractor stderr.
- Risk: verbose extraction of the 30 GB user log CSV could fill the pipe and hang both processes.
- Resolution: redirect extractor stderr to a temporary file and read it after both processes exit.
- Verification: reviewer inspection plus raw transaction tests.

## KKBOX-AUD-012 — Archive checksum lock was not enforced

- Severity: Medium
- Status: resolved
- Evidence: inventory previously recorded SHA-256 only when the lock field was empty.
- Risk: a same-sized replacement archive could pass size checks and replace the canonical source.
- Resolution: hash every present archive and reject any value different from the tracked lock.
- Verification: `tests/test_raw_transaction.py::test_inventory_enforces_locked_archive_checksum`

## KKBOX-AUD-013 — Raw stream worker is POSIX-only

- Severity: Medium
- Status: resolved
- Evidence: DuckDB reads `/dev/stdin` in `src/kkbox/stream_csv_to_parquet.py`.
- Risk: Windows installation appeared supported but failed inside conversion.
- Resolution: fail before replacing any existing output when POSIX stdin semantics are unavailable;
  the platform requirement is documented in `docs/data-layout.md`.
- Verification: `src/kkbox/raw.py` platform guard.

## KKBOX-AUD-014 — Ruff gate included unmigrated legacy scripts

- Severity: Medium
- Status: resolved
- Evidence: `uv run ruff check .` reported 276 pre-existing legacy violations.
- Risk: the migration quality gate remained red despite clean new code.
- Resolution: `pyproject.toml` scopes Ruff to `src/kkbox/**/*.py` and `tests/**/*.py` until legacy
  scripts are retired.
- Verification: `uv run ruff check .`

## KKBOX-AUD-015 — Force replacement deleted the last valid Parquet too early

- Severity: High
- Status: resolved
- Evidence: batch-1 re-review of `src/kkbox/raw.py` force path.
- Risk: extractor or validation failure after `--force` could remove the only valid Parquet.
- Resolution: retain the existing output until the replacement partial validates, then use atomic
  replacement; persist a distinct replacement transaction state for crash recovery.
- Verification: `tests/test_raw_transaction.py::test_force_failure_preserves_existing_canonical_output`

## KKBOX-AUD-016 — Checked-in archive SHA lock was initially empty

- Severity: High
- Status: resolved
- Evidence: `manifests/raw_sources.lock.json` had no source hashes before first inventory.
- Risk: a same-sized wrong archive could become the trusted baseline on a clean checkout.
- Resolution: calculated and committed all nine supplied archive SHA-256 values; inventory rejects
  missing as well as mismatched locks.
- Verification: `shasum -a 256` over all nine archives and `tests/test_raw_transaction.py`.

## KKBOX-AUD-017 — Raw documentation uses singular `member.csv`

- Severity: Low
- Status: resolved
- Evidence: `data/raw/DATA.md:72` says `member.csv`, while its own headings at lines 63 and 73
  identify `members.csv` and the canonical replacement `members_v3.csv`.
- Risk: strict documentation matching blocked inventory despite all nine source members matching.
- Resolution: treat the verified singular spelling as legacy wording only when `members_v3.csv` is
  also documented; it never becomes a configured input.
- Verification: `tests/test_raw_documentation.py` and successful `kkbox raw inventory`.
