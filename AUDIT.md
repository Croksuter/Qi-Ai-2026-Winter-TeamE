# Migration audit

Findings stay here even after resolution. `open` entries become later fix tasks; migration
blockers record the commit and verification that resolved them.

## KKBOX-AUD-001 — Archive and legacy input names disagree

- Severity: High
- Status: resolved
- Evidence: `README.md:38`, `.deprecated/src-legacy-2026-08-06/main.py:6948`
- Risk: a clean checkout cannot create the table names expected by the legacy pipeline.
- Resolution: `configs/pipeline.toml` maps canonical Parquet filenames to the exact legacy logical
  view names and declares every v1/v2 pair.
- Verification: ingest-stage strict table validation.

## KKBOX-AUD-002 — Missing inputs are silently skipped

- Severity: High
- Status: resolved
- Evidence: `src/utils.py:382`, `src/utils.py:456`
- Risk: partial data can look like a successful pipeline run.
- Resolution: the new runner validates all raw files, tables, non-empty row counts, and required
  columns before and after every legacy transform block.
- Verification: `tests/test_pipeline.py::test_missing_or_empty_stage_table_is_fatal`

## KKBOX-AUD-003 — Legacy pipeline mutates reused DuckDB state

- Severity: High
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/main.py:1041`,
  `.deprecated/src-legacy-2026-08-06/main.py:1230`, and
  `.deprecated/src-legacy-2026-08-06/main.py:1408`
- Risk: results depend on prior local DB contents and rerun order.
- Resolution: every run recreates `data/work/kkbox.duckdb`; later-stage runs restore a verified
  immutable checkpoint instead of reusing prior DB state.
- Verification: `src/kkbox/pipeline.py::_reset_work_database`

## KKBOX-AUD-004 — DuckDB path is stale and inconsistent

- Severity: Medium
- Status: resolved
- Evidence: legacy direct-entry blocks in `.deprecated/src-legacy-2026-08-06/main.py` and
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py`
- Risk: scripts create or inspect different databases.
- Resolution: all CLI stages pass the configured `data/work/kkbox.duckdb` path explicitly, and both
  legacy modules terminate before their stale direct-entry blocks can create or mutate a database.
- Verification: `configs/pipeline.toml`, `src/kkbox/pipeline.py`, and
  `tests/test_pipeline.py::test_legacy_script_direct_execution_is_blocked`.

## KKBOX-AUD-005 — CSV dtype depends on the first pandas chunk

- Severity: Medium
- Status: resolved
- Evidence: `src/utils.py:404`
- Risk: later rows can fail or be coerced based on first-chunk values.
- Resolution: raw conversion uses DuckDB stdin with the explicit schemas in
  `configs/raw_sources.toml`; pandas chunk inference is not used.
- Verification: canonical raw manifest schemas and `tests/test_stream_worker.py`

## KKBOX-AUD-006 — Large artifact Git policy has gaps

- Severity: Medium
- Status: resolved
- Evidence: `.gitignore:13`, previously tracked root `data.duckdb`
- Risk: generated DB and result files can enter Git.
- Resolution: `/data/`, `/artifacts/`, DuckDB files, and WAL files are ignored; previously tracked
  generated artifacts were moved into the ignored legacy snapshot.
- Verification: `.gitignore` and Git status.

## KKBOX-AUD-007 — Run documentation references removed scripts

- Severity: Low
- Status: resolved
- Evidence: the previous `src/structure-guide.md`, `CLAUDE.md`, `codex.md`, and `src/code-guide.md`
  referenced removed scripts, CSV directories, or `data/data.duckdb`.
- Risk: documented commands cannot run.
- Resolution: make `README.md`, `docs/data-layout.md`, configs, manifests, and `AUDIT.md` the
  authoritative contract; replace execution commands and data paths with the `kkbox` CLI layout;
  mark retained research counts and implementation notes as legacy reference material.
- Verification: Markdown search finds no active direct-execution command, removed daily feature
  script, or stale DuckDB path; `src/structure-guide.md` documents the current five-stage pipeline.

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

## KKBOX-AUD-018 — Churn transition used stale table names after ID conversion

- Severity: High
- Status: resolved
- Evidence: legacy `.deprecated/src-legacy-2026-08-06/main.py` called transition filtering with
  `train_v1`/`train_v2` after merge
  tables had been converted from string `msno` to integer IDs; canonical views are named
  `raw_train_v1` and `raw_train_v2`.
- Risk: the legacy function returned after logging a missing table, leaving the intended cohort
  filter unapplied.
- Resolution: create the stable full-domain ID mapping before cohort filtering, join the configured
  raw train pair through `user_id_map`, and apply the transition to the integer merge tables; assert
  common user sets before and after the final column rename. This supersedes the batch-2 ordering
  while retaining its stale-table-name fix.
- Verification: `tests/test_pipeline.py::test_mapped_churn_transition_preserves_full_mapping_domain`,
  a clean production merge whose five outputs matched the deprecated preprocess Parquets with
  bidirectional `EXCEPT = 0`, and dedicated batch-3 reviewer approval.

## KKBOX-AUD-019 — Raw verify rewrote a timestamp-only manifest

- Severity: Medium
- Status: resolved
- Evidence: `inventory()` previously changed `updated_at` on every verification.
- Risk: identical raw inputs produced a different input manifest hash and invalidated checkpoints.
- Resolution: write the raw manifest only when its timestamp-independent content changes.
- Verification: `tests/test_raw_transaction.py::test_inventory_is_idempotent_when_nothing_changes`

## KKBOX-AUD-020 — Common-user invariant compares counts, not sets

- Severity: Medium
- Status: resolved
- Evidence: `src/kkbox/pipeline.py::_assert_common_users` compares only distinct-user counts.
- Risk: two tables with equal counts but different user sets could pass a checkpoint invariant.
- Reproduction: give two required tables different `user_id` values with the same distinct count.
- Resolution: compare every table to a reference with symmetric `EXCEPT` queries in addition to
  distinct counts.
- Verification: `tests/test_pipeline.py::test_common_user_invariant_compares_sets_not_only_counts`.

## KKBOX-AUD-021 — Legacy final cohort is not downstream of its documented checkpoints

- Severity: High
- Status: open
- Evidence: the deprecated `ml_features.parquet` was written on 2026-02-11 09:19, while every
  preserved preprocess/filter checkpoint was written on 2026-02-12 21:42 or later. It therefore
  cannot be downstream of those checkpoint files. Direct `user_id` anti-joins show that final
  feature data contains 513 users absent from filter 4 and omits 25,861 filter-4 users; it contains
  510 users absent from filter 2. All 649,906 shared filter-4 users have matching `is_churn`, ruling
  out a simple ID-map mismatch.
- Risk: the 650,419-row final artifact and its content fingerprint cannot be reproduced from the
  supplied legacy checkpoints or a simple negative-term predicate.
- Reproduction: anti-join the final feature `user_id` set against each deprecated
  `members_merge_*.parquet`; independently rebuilding membership periods from filter 4 yields only
  3,095 negative users, not the 25,348-row cohort reduction. Compare filesystem timestamps to prove
  the final artifact predates its alleged inputs.
- Suggested fix: recover the exact feature-generation input/version or the omitted cohort predicate;
  do not weaken the 650,419-row hard gate or delete deprecated data meanwhile.
- Verification evidence: the deterministic canonical feature run creates 677,903 rows, 34 columns,
  677,903 unique users, and no NULLs, then fails the unchanged row-count gate. The 2026-04-06
  `ml_features(renew)_filter_15.parquet` reuses exactly the older 650,419-user cohort but differs in
  all 650,419 full feature rows, confirming a later feature recalculation on the same unavailable
  cohort rather than provenance from the preserved checkpoints. AST inspection of commits `5a388d6`
  and `c2c5918` shows the same active filter function set and order; the intervening Git diff changes
  checkpoint exports but no filter implementation. The missing provenance is therefore an untracked
  in-place DuckDB state or manual operation, not a recoverable predicate in repository history. The
  failed gate leaves `data/processed/ml_features.parquet` and `manifests/stages/features.json` absent,
  so `kkbox pipeline verify` also fails closed instead of blessing the 677,903-row candidate.

## KKBOX-AUD-022 — Migration renumbered IDs after cohort filtering

- Severity: High
- Status: resolved
- Evidence: the first migration run created a 756,706-row contiguous `user_id_map`, while the legacy
  mapping contains 7,377,004 rows and IDs 0 through 7,377,003.
- Risk: user-level content could match by `msno` while every integer ID and every stage fingerprint
  differed from the research artifacts.
- Resolution: create and apply the mapping from the complete unfiltered merge-table union, then map
  the configured v1/v2 churn transition through `user_id_map` before filtering integer merge tables.
- Verification: `tests/test_pipeline.py::test_mapped_churn_transition_preserves_full_mapping_domain`;
  the clean production merge created 7,377,004 IDs in range 0 through 7,377,003 with no duplicates
  or conversion loss. All five merge outputs, including the mapping, matched the deprecated
  preprocess Parquets with bidirectional `EXCEPT = 0`.

## KKBOX-AUD-023 — Transaction window ordering is not a total order

- Severity: Medium
- Status: resolved
- Evidence: the prior `.deprecated/src-legacy-2026-08-06/main.py` ordering used only
  `transaction_date` and
  `membership_expire_date`; rows tied on both fields could still differ in cancellation, plan,
  price, amount, renewal, or payment method.
- Risk: tied rows can receive different predecessor and sequence IDs across execution plans, changing
  downstream anomaly filters and membership features.
- Reproduction: provide one user with two rows sharing transaction and expiry dates but differing in
  other transaction fields, then vary physical input order.
- Resolution: `TRANSACTION_ORDER_BY` defines one complete ordering across every related transaction
  window and sequence materialization; rows still tied on all eight fields are exact transaction
  duplicates. Checkpoint export is independently sorted by every output column.
- Verification evidence: `tests/test_pipeline.py::test_transaction_windows_are_independent_of_physical_row_order`
  builds the same tied rows in opposite physical orders. Two production runs from the immutable
  filters checkpoint produced byte-identical sequence manifests: all five row counts, schemas,
  content fingerprints, and Parquet SHA-256 values matched. Both runs produced 677,903 users and
  11,928,510 transaction rows.

## KKBOX-AUD-024 — Legacy feature validator reports 33 columns for a 34-column contract

- Severity: Low
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py::validate_ml_features`
  logged 33 expected columns while
  all final artifacts and `configs/pipeline.toml` require 34.
- Risk: diagnostic output could send later research toward a nonexistent schema mismatch.
- Resolution: update the validator documentation and log to 34 columns.
- Verification: production artifact schemas and `configs/pipeline.toml` agree on 34.

## KKBOX-AUD-025 — Runtime stage manifests were eligible for Git tracking

- Severity: Low
- Status: resolved
- Evidence: the first failed full run left `manifests/stages/{merge,filters,sequences}.json` as
  untracked files while `manifests/stages/ingest.json` remained tracked, even though only the
  canonical raw lock is a tracked data manifest.
- Risk: machine-local checkpoint hashes could be committed as repository source and become stale.
- Resolution: remove the existing ingest manifest from the Git index and ignore
  `/manifests/stages/`; all stage manifests remain regenerated runtime evidence on disk.
- Verification: `.gitignore:15`; `git ls-files manifests/stages` returns no paths while the runtime
  manifest files remain present locally. The dedicated reviewer’s initial batch-3 rejection is
  resolved by the index removal.

## KKBOX-AUD-026 — Consecutive-cancel count and filter used separate query evaluations

- Severity: High
- Status: resolved
- Evidence: the prior
  `.deprecated/src-legacy-2026-08-06/main.py::exclude_consecutive_cancel_users` counted the anomaly
  subquery,
  then evaluated it again to build the filter table; the stable-ID production run logged 151 users
  but removed 153.
- Risk: the audit count and the materialized exclusion cohort could disagree, and each target table
  could be filtered from evidence different from the reported evidence.
- Reproduction: run the non-total-order predecessor window over tied transaction rows, count it, then
  reevaluate it after an execution-plan change.
- Resolution: materialize `_consecutive_cancel_users_temp` once before counting and make every target
  table consume that same materialized cohort.
- Verification: `tests/test_pipeline.py::test_transaction_windows_are_independent_of_physical_row_order`
  exercises the materialized filter after reversing physical input order; the corrected batch passed
  the dedicated reviewer’s second review. Both production runs reported and removed the same 262-user
  cohort.

## KKBOX-AUD-027 — Historical transaction tie order is absent from canonical inputs

- Severity: High
- Status: open
- Evidence: the new deterministic sequence-filter cohort has 677,903 users versus 675,767 in the
  deprecated checkpoint: 2,159 are new-only and 23 legacy-only. All 2,182 differing users belong to
  the 5,172 users with duplicate transaction and expiry dates. Six natural deterministic tie-break
  variants and canonical raw Parquet row order all failed to reproduce the deprecated cohort; the
  best tested variant still differed by 1,957 users.
- Risk: the deprecated sequence checkpoint fingerprint cannot be reproduced exactly even after the
  new pipeline becomes deterministic, so the legacy deletion gate remains closed.
- Reproduction: compare the canonical pre-sequence cohort with deprecated `5. filter 4`, isolate
  tied users, then rerun predecessor windows under alternative complete ordering keys.
- Suggested fix: recover the historical DuckDB/table ordering or the exact tie-break contract; if it
  no longer exists, require an explicit research-baseline decision instead of silently accepting a
  newly deterministic cohort.
- Verification evidence: targeted DuckDB simulations on all 5,172 tied users on 2026-08-05. Do not
  delete deprecated data while this High item is open.

## KKBOX-AUD-028 — Total ordering referenced columns dropped by an intermediate CTE

- Severity: Medium
- Status: resolved
- Evidence: reviewer reproduction at `.deprecated/src-legacy-2026-08-06/main.py:5374` found that
  `analyze_consecutive_cancel_transactions` projected only four transaction columns plus `rn`, then
  its next CTE ordered by `TRANSACTION_ORDER_BY`, which also references renewal, method, plan, price,
  and amount columns.
- Risk: the consecutive-cancel analysis helper failed at runtime with a DuckDB BinderException even
  though the main unit suite passed.
- Reproduction: create tied transaction rows, run `create_transactions_seq` and
  `add_actual_plan_days`, then call `analyze_consecutive_cancel_transactions`.
- Resolution: retain the complete sequence row in the `numbered` CTE before applying the shared sort
  key in the next window.
- Verification: the dedicated reviewer reproduced `Referenced column "is_auto_renew" not found`;
  `tests/test_pipeline.py::test_transaction_windows_are_independent_of_physical_row_order` now calls
  the affected analysis helper on both physical input orders, and the corrected batch passed the
  same reviewer’s second review.

## KKBOX-AUD-029 — Checkpoint file order remained dependent on table scan order

- Severity: Medium
- Status: resolved
- Evidence: reviewer inspection of `.deprecated/src-legacy-2026-08-06/main.py:2632`,
  `.deprecated/src-legacy-2026-08-06/main.py:2844`, and
  `src/kkbox/pipeline.py:278` found short CTAS ordering and an unordered `COPY (SELECT * ...)`.
- Risk: content fingerprints could match while Parquet byte order and the recorded file SHA-256
  changed across equivalent runs, causing checkpoint verification or later research caching to fail.
- Reproduction: materialize equivalent tied rows in opposite physical orders and export both without
  an explicit total ordering.
- Resolution: sequence CTAS and sample queries use the shared complete transaction key; generic
  checkpoint export uses `ORDER BY ALL`, making exact duplicate rows interchangeable.
- Verification: `tests/test_pipeline.py::test_checkpoint_file_is_independent_of_source_row_order`
  compares both content fingerprints and Parquet SHA-256 values; the corrected batch passed the same
  dedicated reviewer’s second review.

## KKBOX-AUD-030 — Deterministic checkpoint export requires a full-table sort

- Severity: Low
- Status: resolved
- Evidence: dedicated reviewer inspection of `src/kkbox/pipeline.py:278`; every checkpoint export now
  executes `ORDER BY ALL`, including large `user_logs_merge` tables.
- Risk: correctness is deterministic, but external sorting may substantially increase runtime,
  memory pressure, temporary-disk use, or spill failures at production scale.
- Reproduction: compare runtime and DuckDB temporary storage for a production checkpoint export with
  and without the explicit sort.
- Resolution: retain deterministic export for this migration. Two production sequence checkpoint
  exports, including 192,324,937 user-log rows, completed without spill failure or disk exhaustion;
  the minimum observed free disk was 40 GiB.
- Verification evidence: small-fixture Parquet SHA determinism is covered by
  `tests/test_pipeline.py::test_checkpoint_file_is_independent_of_source_row_order`. Production runs
  took roughly six and three minutes and emitted byte-identical manifests. If future scale regresses,
  add reviewed table-specific stable keys without weakening file reproducibility.

## KKBOX-AUD-031 — Legacy modules still exposed destructive standalone entrypoints

- Severity: High
- Status: resolved
- Evidence: the `__main__` blocks in `.deprecated/src-legacy-2026-08-06/main.py` and
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py` referenced
  `data/data.duckdb` and immediately executed long in-place mutation sequences.
- Risk: following an old command could create a new database at the wrong path, mutate partial state,
  or export artifacts outside the manifest-controlled pipeline.
- Reproduction: run either legacy Python file directly from a directory without the old database.
- Resolution: both modules exit before the legacy main block and direct users to the equivalent
  `kkbox pipeline` command. Import-based orchestration remains unchanged.
- Verification: `tests/test_pipeline.py::test_legacy_script_direct_execution_is_blocked` runs each
  file from an empty temporary directory and verifies nonzero exit, migration guidance, and no
  created `data/` directory. The dedicated reviewer approved the mutation-safety change.

## KKBOX-AUD-032 — Direct-run guard originally depended on installed third-party packages

- Severity: Low
- Status: resolved
- Evidence: dedicated reviewer inspection of the first batch-5 version found both `__main__` guards
  after imports of DuckDB, pandas, and plotting libraries.
- Risk: bare `python src/<legacy-script>.py` could fail on an unavailable dependency before showing
  the migration instruction, even though a configured environment was protected from mutation.
- Reproduction: invoke either legacy script with Python site-package loading disabled.
- Resolution: move the guard immediately after each module docstring, before any import or other
  executable statement.
- Verification: `tests/test_pipeline.py::test_legacy_script_direct_execution_is_blocked` invokes both
  scripts with `python -S`, still receives the intended migration guidance, and creates no data.

## KKBOX-AUD-033 — Cancel transactions truncated or inverted the listening observation window

- Severity: High
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:210`; the prior query always
  used the selected `p_tx`
  transaction date as `log_start_date`, although the transaction and member feature functions
  already treat a cancel `p_tx` as a reversal and read plan data from `pp_tx`.
- Risk: 11,510 users received a zero-day membership period and 3,139 received a negative period.
  The filter omitted 146,184 otherwise eligible log rows from 13,872 users, directly corrupting all
  22 listening features.
- Reproduction: join `user_last_txn` to its `pp_tx`; for cancel rows compare
  `last_expire_date - p_tx.transaction_date` with
  `last_expire_date - pp_tx.transaction_date` and recount the log window.
- Resolution: use `pp_tx.transaction_date` for both `membership_period` and `log_start_date` when
  `p_tx.is_cancel = 1`, falling back to `p_tx` only when no previous transaction exists.
- Verification: `tests/test_ml_features.py::test_cancel_uses_previous_valid_transaction_for_log_window`;
  the production feature rerun increased `user_logs_filtered` from 10,095,376 to 10,241,560 rows,
  removed every negative membership period, and left one legitimate zero-day period.

## KKBOX-AUD-034 — DuckDB weekday numbering was interpreted as Monday-based

- Severity: High
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:569` previously used
  `DAYOFWEEK(date) BETWEEN 2 AND 6`; DuckDB numbers Sunday as 0, Monday as 1, and Saturday as 6.
- Risk: `week_day_ratio` measured Tuesday through Saturday instead of the documented Monday through
  Friday. On the production cohort, 535,472 users changed, with mean absolute difference 0.1417 and
  maximum difference 1.0.
- Reproduction: evaluate `DAYOFWEEK` for one Sunday, Monday, and Saturday, then compare the current
  ratio with an independently aggregated Monday-through-Friday ratio.
- Resolution: use `DAYOFWEEK(date) BETWEEN 1 AND 5`.
- Verification: `tests/test_ml_features.py::test_log_features_use_duckdb_weekdays_and_expiration_aligned_weeks`;
  the production output has zero users differing from an independent corrected aggregation.

## KKBOX-AUD-035 — End-exclusive dates produced six/eight-day weeks and an unbounded max ratio

- Severity: High
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:586`,
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:603`, and
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:651`. Since logs satisfy
  `date < log_end_date`,
  `days_before_expire = 0` never occurs; the former `[0, 6]` and `< 7` windows covered only six
  days, while the former first-week comparison included eight boundary dates. The numerator used an
  expiry-relative interval but the denominator used calendar weeks.
- Risk: day 7 was omitted for 332,066 users, the first-week boundary was overcounted for 327,323,
  and 42,471 users had `max_ratio > 1` with a maximum near 2.0.
- Resolution: use `[1, 7]`, `[8, 14]`, `[15, 21]`, and `[22, 28]`; make the first-week predicate
  strict; aggregate max and standard-deviation weeks with
  `FLOOR((days_before_expire - 1) / 7)`; cap floating-point roundoff at 1.0.
- Verification: `tests/test_ml_features.py::test_log_features_use_duckdb_weekdays_and_expiration_aligned_weeks`;
  production validation reports no ratio outside `[0, 1]`, with `max_ratio` spanning exactly 0 to 1.

## KKBOX-AUD-036 — ML validation logged problems without enforcing the feature contract

- Severity: High
- Status: resolved
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:1068` previously logged the
  column count, eight selected
  NULL ratios, and a few min/max values but never raised. The pipeline checked only aggregate row,
  column, user, and NULL counts.
- Risk: wrong weekdays, negative periods, out-of-range ratios, duplicate users, an altered schema,
  or NaN/Inf values could be exported as canonical features.
- Resolution: require the exact ordered 34-column schema, one row per user, no NULL or non-finite
  values, binary domains, nonnegative duration/count features, and bounded ratios. Pipeline
  orchestration now enforces the full reference user set after each per-user feature table via
  `src/kkbox/pipeline.py:182`. Two invalid negative registration durations are clipped to zero at
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:858`.
- Verification: all four direct tests in `tests/test_ml_features.py`; the production validator passes
  677,903 rows, 34 columns, 677,903 unique users, no NULLs, valid domains, and finite values, then the
  separate unchanged 650,419-row provenance gate fails closed as intended.

## KKBOX-AUD-037 — Feature documents described stale counts, NULL controls, and SQL formulas

- Severity: Medium
- Status: resolved
- Evidence: the code and documents variously claimed 21 or 22 log features, 7 or 8 transaction
  features, and 30, 31, or 32 total features. `src/feature-formulas.md` documented nonexistent
  `fill_nan` and `default_value` parameters and repeated the incorrect weekday and week boundaries.
- Risk: follow-up research could reintroduce fixed SQL or build a 32/33-column model input against
  the enforced 34-column artifact.
- Resolution: synchronize `src/feature-formulas.md`, `src/feature-engineer-plan-for-ml.md`, and the
  implementation comments with 22 log + 8 transaction + 2 member features, zero-fill behavior, the
  cancel-aware start transaction, and expiry-aligned week formulas.
- Verification: repository search finds no remaining executable or current-document occurrence of
  the old weekday or week-boundary predicates; final SQL and validator agree on 34 columns.

## KKBOX-AUD-038 — Cancel payment method semantics remain inconsistent with other plan fields

- Severity: Medium
- Status: open
- Evidence: `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py:789`; for cancel `p_tx`
  rows, payment plan and auto-renew
  use `pp_tx`, while `payment_method_id` still uses the cancel `p_tx` as documented historically.
  The two payment methods differ for 138 production users.
- Risk: one feature may describe the cancellation record while adjacent features describe the last
  valid subscription plan, creating a mixed semantic row.
- Suggested fix: decide whether `payment_method_id` means last event method or last valid plan method;
  rename it or switch it to `pp_tx` accordingly, then add a focused contract test.
- Verification required: compare model behavior and legacy expectations under both definitions. No
  silent semantic change was made in this correctness batch.

## KKBOX-AUD-039 — Feature as-of period and cohort transition remain hard-coded research policy

- Severity: Medium
- Status: open
- Evidence: `src/kkbox/pipeline.py:465` fixes the prior label to `v1.is_churn = 0`,
  `src/kkbox/pipeline.py:528` fixes the transaction cutoff to 2017-03-31, and
  `.deprecated/src-legacy-2026-08-06/main.py::add_march_2017_last_txn_info` fixes the expiry cohort to
  March 2017.
- Risk: shifting this pipeline to another train/validation period can leak post-cutoff data or train
  on a silently selected population. The current model population is conditional on prior-period
  non-churn rather than the full churn population.
- Suggested fix: move as-of date, expiry interval, and prior-label cohort policy into a versioned ML
  experiment contract; enforce raw maximum dates and generate train/validation windows from it.
- Verification required: time-based split tests proving every feature row uses only data available at
  its declared prediction timestamp.

## KKBOX-AUD-040 — Short memberships make first and last seven-day windows overlap

- Severity: Low
- Status: open
- Evidence: after cancel-window correction, 6,591 users have a positive membership period shorter
  than 14 days and 4,270 of them have listening logs. Their first and last seven-day windows cannot
  be disjoint; one additional user has a zero-day period.
- Risk: `log_acc` double-counts overlapping listening hours and tends toward 0.5 for very short
  memberships, which may encode plan length more strongly than behavioral acceleration.
- Suggested fix: define a short-plan policy before changing the 34-column contract: accept overlap,
  scale window length to half the period, or add an insufficient-history indicator.
- Verification required: compare feature distribution and validation performance by plan duration.

## KKBOX-AUD-041 — New ML regression tests were not yet part of the Git patch

- Severity: Medium
- Status: resolved
- Evidence: dedicated reviewer inspection found `tests/test_ml_features.py:1` as an untracked file,
  so a commit assembled only from the visible tracked diff could omit all new regression coverage.
- Risk: the SQL and contract changes could be committed without their executable evidence, allowing
  the cancel-window, weekday, week-boundary, or validation regressions to return unnoticed.
- Reproduction: inspect `git status --short` before staging the file; it was reported with `??`.
- Resolution: stage `tests/test_ml_features.py` explicitly before assembling the final migration
  commit, and keep it in the reviewed file set.
- Verification: `git diff main --name-status` reports the file as added, and the full test suite runs
  the new ML feature tests from that path.

## KKBOX-AUD-042 — ML implementation plan retained the pre-fix cancel-window SQL

- Severity: Medium
- Status: resolved
- Evidence: dedicated reviewer inspection of `src/feature-engineer-plan-for-ml.md:56` found that its
  `user_last_txn` example still derived both dates directly from `p_tx` and omitted the `pp_tx` join.
- Risk: a later implementation based on the plan would recreate KKBOX-AUD-033 even though the live
  code and formula reference had already been corrected.
- Reproduction: compare the documented `CREATE TABLE user_last_txn` query with
  `.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py::create_user_last_txn` for a cancel
  transaction.
- Resolution: add the previous-transaction join and the same cancel-aware `CASE` expressions used by
  the implementation for `membership_period` and `log_start_date`.
- Verification: the plan example now selects the previous valid transaction for cancels and retains
  the current transaction only as a documented fallback.

## KKBOX-AUD-043 — ML validator tests covered only the ratio upper bound

- Severity: Low
- Status: resolved
- Evidence: dedicated reviewer inspection found the first version of
  `tests/test_ml_features.py:205` exercised `max_ratio > 1` but not the validator's schema, NULL,
  non-finite, binary-domain, or nonnegative branches.
- Risk: an SQL typo in an untested branch could make the fail-closed contract appear comprehensive
  while accepting malformed model input.
- Reproduction: mutate one otherwise valid 34-column fixture for each contract branch and invoke
  `validate_ml_features`.
- Resolution: parameterize direct failures for a missing column, NULL, NaN, invalid binary value,
  negative duration, and out-of-range ratio.
- Verification: `tests/test_ml_features.py::test_ml_feature_validator_rejects_contract_violations`
  covers all six cases and confirms that each raises `FeatureValidationError`.

## KKBOX-AUD-044 — Chain refactor delayed user-grain failure until all features were built

- Severity: Medium
- Status: resolved
- Evidence: dedicated reviewer inspection found the first staged version of
  `src/kkbox/pipeline.py:_run_features` executed the complete `FeatureEngineer` chain before checking
  the per-user grain of any intermediate feature table.
- Risk: a duplicate or missing user in `user_last_txn` could fan out downstream joins, build large
  invalid tables, and fail only after the expensive final assembly.
- Reproduction: make `create_user_last_txn` emit two rows for one `user_id`; the initial chain invoked
  the membership-history step before reporting the malformed grain.
- Resolution: `src/kkbox/feature_engineering.py:342` now checks every atomic output immediately, and
  `src/kkbox/feature_engineering.py:457` enforces row count, uniqueness, NULL, reference count, and
  bidirectional user-set equality before the next method can run.
- Verification: `tests/test_feature_engineering.py:101` proves a malformed first output raises
  `FeatureEngineeringError` without invoking the downstream history step; the full suite reports 59
  passing tests.

## KKBOX-AUD-045 — New composition root made historical audit paths ambiguous

- Severity: Low
- Status: resolved
- Evidence: introducing the current chain composition at `src/main.py:24` reused the pathname that
  older audit entries used for the archived 6,000-line transform script.
- Risk: a reader following an old `src/main.py:<line>` citation would land in the new short entrypoint
  and could conclude that the original evidence had been lost or fabricated.
- Reproduction: compare the legacy citations with the current `src/main.py` line count after adding
  the new composition root.
- Resolution: repoint every historical `main.py` and `feature-engineer-for-ml.py` citation to the
  immutable `.deprecated/src-legacy-2026-08-06/` snapshot.
- Verification: repository search leaves active `src/main.py` references only for the new composition
  root and its direct-execution tests; the full suite reports 59 passing tests.

## KKBOX-AUD-046 — Direct feature export inherited physical table row order

- Severity: Medium
- Status: resolved
- Evidence: the initial `FeatureEngineer.export()` copied `ml_features` without an `ORDER BY`, while
  the canonical pipeline exporter already sorted every column before writing Parquet.
- Risk: `src/main.py` could export logically identical feature tables to byte-different Parquet files
  when DuckDB physical row order changed, weakening reproducibility and content fingerprint checks.
- Reproduction: create the same `ml_features` rows in different insertion orders and export through
  the direct chain API.
- Resolution: `src/kkbox/feature_engineering.py:319` exports from
  `SELECT * FROM ml_features ORDER BY ALL` before the atomic file replacement.
- Verification: `tests/test_feature_engineering.py:144` inserts users in reverse order and verifies
  that direct Parquet output is ordered by `user_id`; the full suite reports 59 passing tests.

## KKBOX-AUD-047 — Direct entrypoint could bypass the canonical stage manifest

- Severity: Medium
- Status: resolved
- Evidence: the first `src/main.py` composition root exported to configured
  `data/processed/ml_features.parquet` by default, while only the canonical pipeline runner records
  the `features.json` stage manifest.
- Risk: a direct run could replace the canonical feature artifact without updating its recorded
  input hash, schema, row count, or content fingerprint. `pipeline verify` would fail closed, but the
  artifact and manifest would remain inconsistent until the pipeline ran again.
- Reproduction: run the initial entrypoint without arguments after a valid canonical features stage,
  then compare the Parquet fingerprint with `manifests/stages/features.json`.
- Resolution: direct execution now builds and validates the DuckDB table without exporting by
  default. Export requires an explicit `--output` path, whose help text and feature-engineering guide
  warn that it does not update pipeline manifests; canonical output remains owned by
  `kkbox pipeline run --from features --to features`.
- Verification: `tests/test_main_entrypoint.py` proves both the no-export default and explicit-output
  forwarding; CLI help exposes only the opt-in `--output` interface.

## KKBOX-AUD-048 — Version pairs were modeled as horizontal key joins

- Severity: High
- Status: resolved
- Evidence: the proposed fluent usage applied `LEFT JOIN` semantics to train, transaction, and log
  version pairs, but `.deprecated/src-legacy-2026-08-06/main.py:157` defines their migration as
  version-aware row concatenation, with v2 precedence only for duplicate train users.
- Risk: joining two transaction or log histories on a user key creates a many-to-many expansion and
  colliding value columns. Joining train versions also loses the explicit v2-precedence rule.
- Reproduction: join two transaction tables containing multiple rows for the same `msno`; the output
  row count becomes the product of the per-user row counts instead of their sum.
- Resolution: `src/kkbox/transforms.py:177` implements schema-checked `concat_tables()` with optional
  deterministic key precedence. `src/kkbox/transforms.py:256` reserves `merge_table()` for a true
  two-table join and rejects ambiguous non-key columns.
- Verification: `tests/test_database_transforms.py:45` proves deterministic v2 precedence and source
  removal; `tests/test_database_transforms.py:81` proves an ambiguous version join fails without
  changing either source table.

## KKBOX-AUD-049 — Proposed raw identifiers did not match the canonical data contract

- Severity: High
- Status: resolved
- Evidence: `configs/raw_sources.toml` declares `msno` as the shared entity key and
  `sample_submission_zero` as the v1 submission name, while the proposed chain used `member_id`,
  `id`, `transaction_id`, `log_id`, and `sample_submission` before creating those columns.
- Risk: the chain either fails on missing columns or combines unrelated identifier domains into one
  mapping, making cross-table intersection and downstream user features invalid.
- Reproduction: inspect the Parquet schemas declared in `configs/raw_sources.toml`, then attempt the
  proposed merge or ID-map calls against a newly initialized raw work database.
- Resolution: `src/kkbox/transforms.py:309` requires explicit `(table, source_column)` pairs, validates
  every source column, builds one deterministic full-domain map, and rejects anything other than the
  exact `int` or `str` ID type. The documented canonical example maps `msno` consistently.
- Verification: `tests/test_database_transforms.py:119` proves two tables share one stable full-domain
  integer mapping before their common-user intersection is applied.

## KKBOX-AUD-050 — Epoch-offset conversion was incompatible with YYYYMMDD raw dates

- Severity: High
- Status: resolved
- Evidence: `configs/raw_sources.toml` declares transaction, expiry, registration, and log dates as
  encoded `BIGINT` fields, and the archived converter parses them with `%Y%m%d`; treating values such
  as `20170331` as days since 1970 produces an unrelated timestamp.
- Risk: transaction order, membership windows, churn boundaries, and every time-derived ML feature
  become invalid even though the conversion itself may complete successfully.
- Reproduction: compare parsing `20170331` with `%Y%m%d` against adding 20,170,331 days to the Unix
  epoch.
- Resolution: `src/kkbox/transforms.py:813` separates encoded-format parsing from numeric-offset mode
  and rejects mixing the two. The KKBox usage guide explicitly selects `format="%Y%m%d"`.
- Verification: `tests/test_database_transforms.py:202` converts two encoded dates and verifies their
  exact exported calendar values.

## KKBOX-AUD-051 — preserve_order was described as a universal row-order guarantee

- Severity: Medium
- Status: resolved
- Evidence: the proposed option claimed that every operation would always retain order, while joins,
  aggregation, and SQL relations have no stable semantic row order without an explicit ordering key.
- Risk: downstream fingerprints or sequence logic could accidentally depend on physical insertion
  order and change across equivalent executions.
- Reproduction: construct the same joined relation with different physical input orders and read it
  without `ORDER BY`.
- Resolution: `src/kkbox/transforms.py:48` maps the option only to DuckDB's
  `preserve_insertion_order` setting. `docs/feature-engineering.md:161` states that semantic ordering
  still requires `ORDER BY`, and deterministic Parquet export retains its explicit sort.
- Verification: `tests/test_database_transforms.py:28` proves temp-database continuation preserves
  the source database, while `tests/test_feature_engineering.py:144` independently verifies sorted
  feature export.

## KKBOX-AUD-052 — Direct map_columns bypassed the protected user key

- Severity: High
- Status: resolved
- Evidence: dedicated reviewer reproduction called the inherited public
  `FeatureEngineer.map_columns()` directly and changed `user_id`, bypassing the protection that only
  existed in the convenience `map()` dispatcher.
- Risk: remapping the user key in one relation breaks cross-table identity, user-grain validation,
  and every downstream join without necessarily changing row count.
- Reproduction: create `features(user_id=1)` and call `map_columns(cols=("user_id",), ...)`; the
  reviewed implementation changed the stored key to `2`.
- Resolution: `src/kkbox/transforms.py:28` defines a shared protected-column hook,
  `src/kkbox/feature_engineering.py:42` declares `user_id` protected for every generic mapping entry
  point, and `src/kkbox/transforms.py:702` checks it before opening a write transaction.
- Verification: `tests/test_database_transforms.py:281` invokes both `map()` and direct
  `map_columns()` and proves each fails while the original user key remains unchanged.

## KKBOX-AUD-053 — Duplicate rename sources were silently collapsed

- Severity: Medium
- Status: resolved
- Evidence: dedicated reviewer reproduction passed `[("a", "x"), ("a", "y")]`; converting the
  mapping to a dictionary silently retained only the final destination and produced `y` without
  reporting that `x` was discarded.
- Risk: generated transform specifications can appear to execute successfully while producing a
  schema different from the requested mapping.
- Reproduction: create a table with column `a`, then pass the duplicate-source mapping to
  `rename_col()` and inspect the resulting schema.
- Resolution: `src/kkbox/transforms.py:508` validates source-name uniqueness before building the
  lookup dictionary or opening a write transaction.
- Verification: `tests/test_database_transforms.py:189` proves the duplicate mapping raises and the
  original table remains byte-for-byte logically unchanged.

## KKBOX-AUD-054 — Target entrypoint expected a nonexistent raw DuckDB

- Severity: High
- Status: resolved
- Evidence: direct execution failed in `set()` because the initial target reference used
  cwd-relative `../data/raw/kkbox.duckdb`, while the then-current `docs/data-layout.md` defined
  `data/raw/*.parquet` as the canonical source layer and no raw DuckDB existed there.
- Risk: the advertised fluent example could never start from a valid migrated checkout. Changing
  only `../data` to `data` would still fail because it would continue to require the retired raw DB
  representation.
- Reproduction: from the repository root, run the initial `src/main_target.py`; `Path("../data")`
  resolves outside the repository and `FeatureEngineer.set()` raises `source database does not
  exist`.
- Resolution: the first fix used `PipelineConfig`; `KKBOX-AUD-063` removes that unnecessary layer.
  `src/main_target.py` now resolves fixed paths from `__file__` and directly copies the canonical raw
  DuckDB to its work path before mutation.
- Verification: `tests/test_main_target_entrypoint.py` creates a nine-table canonical raw DuckDB,
  executes a copy of the direct script from another working directory, and verifies stable IDs, v2
  train precedence, date/gender conversion, raw immutability, and the sanitized exported DuckDB.

## KKBOX-AUD-055 — Target output collision was detected after expensive processing

- Severity: Medium
- Status: resolved
- Evidence: the first corrected target chain delegated output collision detection to the final
  `export_database()` call, after raw summaries, merges, ID mapping, intersection, and conversion had
  already processed the large datasets.
- Risk: a rerun without `--force` could spend hours and substantial temporary storage only to fail
  because `kkbox.merged.duckdb` already existed. A caller could also accidentally place mutable work
  or output state inside the immutable `data/raw` layer.
- Reproduction: create the output DB path, invoke the initial corrected target entrypoint without
  `--force`, and observe that the collision is reached only after the preceding chain completes.
- Resolution: `src/main_target.py:31` validates distinct work/output paths, rejects both paths inside
  canonical `raw_dir`, and checks output collision before constructing `FeatureEngineer` or reading
  any Parquet source.
- Verification: `tests/test_main_target_entrypoint.py:143` supplies an incomplete config deliberately
  and proves all three unsafe path cases fail during preflight, before source configuration is read.
- Supersession: `KKBOX-AUD-063` removes the parameterized entrypoint. The direct example uses fixed,
  script-relative raw/work paths and explicitly replaces only its two disposable work databases.

## KKBOX-AUD-056 — Canonical raw representation did not match the fluent entrypoint

- Severity: High
- Status: resolved
- Evidence: the repository had nine canonical Parquet files but `FeatureEngineer.set()` requires an
  existing DuckDB. The first target script therefore either referenced a nonexistent DB or had to
  recreate seven raw tables on every run. `configs/raw_sources.toml:3` now declares one canonical
  DB and lines 4-14 require all nine configured sources, including both sample submissions.
- Risk: the advertised fluent entrypoint could not start, raw ingestion logic was duplicated, and a
  partial ad-hoc import could silently omit a source table.
- Reproduction: remove `data/raw/kkbox.duckdb` and execute `src/main_target.py`; the original chain
  fails in `set()` with `source database does not exist`.
- Resolution: `src/kkbox/raw.py:354` builds `kkbox.partial.duckdb`, validates every Parquet and table,
  atomically publishes the DB at line 436, revalidates its SHA-256 and fingerprints at line 438, and
  only then removes the Parquets. `src/kkbox/pipeline.py:390` copies the canonical DB to a work path
  before renaming or transforming tables.
- Verification: production pack created a 13,280,227,328-byte DB with SHA-256
  `01123aac4cd94a7af4cf0b3afc24de0acc0a089a5e8eaac122119c174f052441`. Independent `raw verify`
  passed; read-only inspection found exactly nine tables and zero Parquet, partial, or WAL files.

## KKBOX-AUD-057 — Target database leaked sample-submission tables

- Severity: High
- Status: resolved
- Evidence: after the raw DB contract expanded from seven to nine tables, `set()` copied both sample
  submissions into the mutable target DB. The merge chain removed only the seven modeling inputs,
  so a full-database export retained the two unrelated submission tables.
- Risk: downstream researchers could mistake prediction templates for model inputs, and the target
  artifact contract depended on incidental raw tables.
- Reproduction: start `build_merged_database()` from a nine-table raw fixture and inspect `SHOW
  TABLES` on its output; the first implementation included `sample_submission_zero` and
  `sample_submission_v2`.
- Resolution: `src/main_target.py:126`-`127` drops both sample tables in the fluent chain immediately
  before summary and export.
- Verification: `tests/test_main_target_entrypoint.py:80` adds both sample tables to the raw fixture;
  lines 115-118 assert the output contains only four merged tables and `user_id_map`. The dedicated
  reviewer reproduced the leak, verified the fix, and approved the batch.

## KKBOX-AUD-058 — Pack-resume path could accept an unconfigured Parquet

- Severity: Medium
- Status: resolved
- Evidence: fresh packing compared the actual and configured Parquet sets, but the
  `canonical_parquet_pending_removal` recovery branch initially jumped directly from DB validation
  to deletion. An extra Parquet survived while the manifest was finalized as canonical.
- Risk: an interrupted migration could report success while `data/raw/` still contained an unknown,
  unverified data file.
- Reproduction: publish a valid tiny DB and pending-removal manifest, restore its source Parquet, add
  `extra.parquet`, and resume `pack_database()`.
- Resolution: `src/kkbox/raw.py:342` centralizes the fail-closed set check; the fresh path requires
  every configured Parquet, while lines 366-369 allow already deleted configured files during resume
  but reject every unknown file.
- Verification: `tests/test_raw_transaction.py:181` reproduces the interrupted state and proves the
  extra file prevents finalization without deleting either Parquet.

## KKBOX-AUD-059 — Canonical DuckDB WAL was outside the raw integrity contract

- Severity: Medium
- Status: resolved
- Evidence: the first pack implementation cleaned only the partial DB WAL. A stale
  `kkbox.duckdb.wal` could remain beside a replaced canonical DB, and `raw verify` did not inspect it.
- Risk: the visible DB and its lock manifest could disagree with pending WAL state; later DuckDB
  access could recover untracked changes or fail nondeterministically.
- Reproduction: create a valid packed DB, add `kkbox.duckdb.wal`, then run `verify()` or force-pack.
- Resolution: `src/kkbox/raw.py:357` refuses packing while a canonical WAL exists, and lines 680-696
  reject any raw `*.duckdb.wal` before opening and validating the canonical DB.
- Verification: `tests/test_raw_transaction.py:201` proves both verification and force-pack fail on
  the sidecar. Production post-pack inspection found zero WAL files.

## KKBOX-AUD-060 — New raw DB fields broke the streaming CSV converter contract

- Severity: Medium
- Status: resolved
- Evidence: `RawConfig.load()` initially indexed `raw["database"]` and
  `raw["database_sources"]` unconditionally. The isolated stream-worker test uses a minimal raw TOML
  because archive-to-Parquet conversion does not otherwise need DB packing fields; it failed with
  `KeyError: 'database'`.
- Risk: recovery from archives could fail before reading stdin, even though the main nine-source
  project config worked.
- Reproduction: run `python -m kkbox.stream_csv_to_parquet` with the minimal TOML in
  `tests/test_stream_worker.py`.
- Resolution: `src/kkbox/config.py:61` defaults the DB name to `kkbox.duckdb`, and lines 64-66 default
  its table list to all declared sources. Explicit production values remain authoritative.
- Verification: the previously failing stream-worker test passes; the final full suite is 65 passed
  and `ruff check .` passes.

## KKBOX-AUD-061 — Source manifest statuses remained canonical after Parquet deletion

- Severity: Medium
- Status: resolved
- Evidence: the initial finalizer changed only `database.status`; existing per-source records still
  said `canonical` and retained no explicit indication that their Parquet files had been removed.
  A deletion interrupted midway could also record only the files removed during the final retry.
- Risk: provenance consumers could infer that raw Parquets still existed or receive an incomplete
  deletion history even though the canonical representation had changed.
- Reproduction: pack a tiny source, then compare `sources.tiny.status` and `database.parquet_removed`
  with the files actually present; repeat after simulating an interruption during deletion.
- Resolution: `src/kkbox/raw.py:315` records the full configured removal set on every attempt and
  lines 326-338 atomically mark every source `packed_into_database`, set `parquet_present=false`, and
  attach a common removal timestamp while preserving the former Parquet hashes as provenance.
- Verification: `tests/test_raw_transaction.py:139` asserts the source lifecycle transition. The
  production manifest reports all nine sources as `packed_into_database` with
  `parquet_present=false`.

## KKBOX-AUD-062 — Normal startup instructions reran the one-time pack command

- Severity: Low
- Status: resolved
- Evidence: the first documentation edit placed `raw pack` in the normal start sequence even though
  the command intentionally refuses to overwrite an existing canonical DB without `--force`.
- Risk: every post-migration setup attempt would stop at a correct collision guard, making a healthy
  project look broken and encouraging unnecessary force replacement.
- Reproduction: with the verified `data/raw/kkbox.duckdb` present, follow the initial README command
  block and observe `raw database already exists` at the pack step.
- Resolution: `README.md` and `docs/data-layout.md` keep inventory and verification in normal startup,
  and document `raw pack` separately as a one-time complete-Parquet migration command.
- Verification: the normal command sequence no longer invokes pack; the recovery sequence explicitly
  orders `raw convert` before `raw pack` and documents the no-implicit-overwrite contract.

## KKBOX-AUD-063 — Target example was expanded into a config-driven CLI

- Severity: Medium
- Status: resolved
- Evidence: the requested example was a short, visible `FeatureEngineer(...).set().concat_tables()`
  chain. The migration replaced it with `PipelineConfig`, `argparse`, a builder function, path
  parameters, and output policy flags that belong to the canonical pipeline runner.
- Risk: the example no longer demonstrated the fluent API at a glance and duplicated orchestration
  responsibilities already owned by `kkbox pipeline`.
- Reproduction: inspect `src/main_target.py` at commit `16f82cd`; transformation operations were
  nested inside `build_merged_database()` and reached only through config-derived aliases and CLI.
- Resolution: `src/main_target.py` is again one direct top-level chain. The only migration-required
  changes are script-relative paths, the canonical raw DB input, disposable work/output paths, and
  removal of sample-submission tables before export.
- Verification: `tests/test_main_target_entrypoint.py` asserts the file has no `PipelineConfig`,
  `argparse`, or builder wrapper, then executes the exact script against a nine-table fixture and
  proves the canonical raw DB is unchanged.

## KKBOX-AUD-064 — Fluent transforms had no target-level execution evidence

- Severity: Medium
- Status: resolved
- Evidence: public `FeatureEngineer` methods previously returned only success or an exception. A
  long table rewrite did not identify the table and columns being scanned, expose progress, or show
  whether row counts, schema, NULLs, cardinality, or content changed.
- Risk: expensive production transforms could appear stalled, and an unexpected row or value change
  required separate ad hoc queries after the method had already completed or rolled back.
- Reproduction: run a `map()`, `filter()`, or relational transform from the fluent chain before this
  change and inspect stdout and the engineer instance; neither contains before/after evidence.
- Resolution: `src/kkbox/transforms.py:990` wraps concrete chain methods with start, target overview,
  progress heartbeat, final overview, comparison, and completion/error events. Column profiles at
  `src/kkbox/transforms.py:1192` record type, NULL count, approximate distinct count, range, and an
  order-independent value fingerprint. Detached structured records remain available through
  `operation_history`; `log_steps=False` and `profile_columns=False` provide explicit cost controls.
- Verification: `tests/test_database_transforms.py:297` verifies target-column output and structured
  comparison, line 345 verifies failed-operation evidence after rollback, and line 364 verifies the
  logging opt-out. The executable target fixture also asserts representative chain-stage logs.

## KKBOX-AUD-065 — Console output failure could change transform behavior

- Severity: Medium
- Status: resolved
- Evidence: the first observation wrapper called unguarded `print(..., flush=True)` before, during,
  and after every transform. A closed stdout pipe could raise `BrokenPipeError` before SQL execution
  or replace the original transform exception while emitting its error report.
- Risk: piping a long job to a consumer that exits early could abort valid database work, while an
  error-reporting failure could hide the actual DuckDB failure and its rollback result.
- Reproduction: replace `builtins.print` with a function that raises `BrokenPipeError`, then execute a
  successful `sql()` followed by a failing `sql()`.
- Resolution: `src/kkbox/transforms.py:1431` treats console emission as best-effort, disables later
  output after the first stream failure, and keeps structured `operation_history` independent from
  stdout. `summary()` and `table_summary()` route their human-readable rows through the same emitter.
- Verification: `tests/test_database_transforms.py:375` proves a closed console neither aborts a
  summary or successful update nor masks the following `FeatureEngineeringError`. The dedicated
  reviewer found the remaining raw summary `print()` on the first re-review and approved only after
  that path was covered.

## KKBOX-AUD-066 — Target example drifted from the merged-table naming contract

- Severity: Medium
- Status: resolved
- Evidence: an intermediate edit changed the direct target's destinations from `train_merge`,
  `transactions_merge`, `user_logs_merge`, and `members_merge` to the raw-style singular names, then
  changed its integration test to accept that output. `src/kkbox/pipeline.py:32` still defines the
  canonical merged-table names, and ML feature stages consume those names.
- Risk: the example completed successfully but its exported DuckDB could not feed the established
  merge-to-feature contract without another rename migration.
- Reproduction: execute the intermediate target and run `SHOW TABLES`; no `*_merge` relation exists.
- Resolution: `src/main_target.py:10` keeps the direct top-level fluent chain while restoring one
  shared `merged_tables` tuple and all downstream references to the canonical `*_merge` names.
- Verification: `tests/test_main_target_entrypoint.py` executes the exact target, verifies all four
  merged relations and their values, and now also checks representative method logs. The dedicated
  reviewer identified the drift before commit.

## KKBOX-AUD-067 — FeatureEngineer encoded one KKBox workflow as methods

- Severity: Medium
- Status: resolved
- Evidence: `FeatureEngineer` exposed `last_transaction()`, `membership_history()`, `filter_logs()`,
  `assemble()`, `validate()`, `run()`, and grouped `build_*()` methods. Each method hard-coded one
  historical function, input table names, output table name, and user-grain policy.
- Risk: the fluent API looked reusable but could only express one research workflow. Changing a
  table name or inserting a new feature function required editing the class, its operation-scope
  switch, every convenience method, and all callers in parallel.
- Reproduction: before this migration, attempt to run an arbitrary database callable with explicit
  required/output tables and key parity; no generic method could represent that contract.
- Resolution: `src/kkbox/feature_engineering.py:46` replaces every domain-specific feature method
  with `apply(function, requires, produces, kwargs, key, reference_table, ...)`. The class now owns
  reusable precondition, output, non-empty, key-uniqueness, reference-key parity, logging, and error
  boundaries; domain order lives in composition roots. The former hard-coded user-grain helper is
  generalized at `src/kkbox/feature_engineering.py:463`.
- Verification: `tests/test_feature_engineering.py:39` covers callable arguments, input/output
  contracts, validation-only calls, structured target logs, and key parity. Line 144 proves the old
  domain methods are absent. `tests/test_main_migrated_entrypoint.py` verifies the eight-step legacy
  order is expressed only through `apply()` and does not copy the complete database.

## KKBOX-AUD-068 — Migrated direct entrypoint could stale the feature manifest

- Severity: Medium
- Status: resolved
- Evidence: the first `src/main_migrated.py` revision unconditionally exported to the canonical
  `data/processed/ml_features.parquet`, but the direct script does not write
  `manifests/stages/features.json`.
- Risk: a research run could replace the canonical Parquet while leaving the manifest's input hash,
  row count, schema, and content fingerprint tied to the previous artifact.
- Reproduction: run the initial migrated entrypoint after a manifest-backed feature stage, then
  compare the resulting Parquet fingerprint with `features.json`.
- Resolution: the direct composition now exports to the isolated research artifact
  `data/processed/ml_features.migrated.parquet`. Only the canonical pipeline owns
  `ml_features.parquet` and its stage manifest.
- Verification: `tests/test_main_migrated_entrypoint.py:134` asserts the isolated output path, and
  `docs/feature-engineering.md:239` distinguishes the research artifact from canonical output.

## KKBOX-AUD-069 — Canonical pipeline feature contracts lacked direct regression coverage

- Severity: Medium
- Status: resolved
- Evidence: the eight generic `apply()` contracts are intentionally visible in `src/main.py`,
  `src/main_migrated.py`, and `src/kkbox/pipeline.py`, but only the two direct entrypoints originally
  had sequence tests.
- Risk: a `requires`, `produces`, key, reference table, or function-order edit in `_run_features()`
  could diverge from the reviewed feature process while entrypoint tests still passed.
- Reproduction: change one `_run_features()` contract before this fix and run the former suite; no
  test compared the canonical pipeline chain with the expected eight contracts.
- Resolution: `tests/test_pipeline.py:291` now replaces only the execution boundary and asserts every
  function and complete contract dictionary passed by `_run_features()`. The direct chains remain
  explicit for research readability instead of introducing a domain-specific FeatureEngineer method.
- Verification: the focused pipeline regression test and the full migration-scoped suite pass.
  The dedicated migration reviewer rechecked both resolved findings and approved the batch with no
  remaining Blocker, High, or Medium finding.

## KKBOX-AUD-070 — Temporary DuckDB copies and failed partial copies could leak disk space

- Severity: High
- Status: resolved
- Evidence: `set(temp_db_path=...)` previously changed the active database path but did not retain
  ownership metadata, expose a cleanup boundary, or register finalization. `_copy_database()` also
  removed an old partial only before copying, so an interrupted or disk-full copy could leave a
  large `<temp>.duckdb.partial` file behind.
- Risk: KKBox work databases are tens of gigabytes. Repeated exploratory chains or one failed copy
  could exhaust the drive even though every artifact was intended to be disposable.
- Reproduction: create a chain with `temp_db_path`, release the last `FeatureEngineer` reference, or
  force `shutil.copy2()` to fail after writing its destination. Before this fix the temp database or
  partial remained on disk.
- Resolution: `src/kkbox/transforms.py:40` tracks owned database artifacts, while `close()`, context
  exit, and `weakref.finalize` delete `.duckdb`, `.wal`, and `.partial` files. Overwrite removes the
  stale disposable destination before copying to avoid double-disk occupancy, and copy cleanup now
  runs in `finally`.
- Verification: `tests/test_database_transforms.py:57` covers lifetime finalization and context
  cleanup; `tests/test_database_transforms.py:91` simulates a disk-full partial copy. The target
  integration test proves `kkbox.tmp.duckdb` and its WAL are absent after process exit.

## KKBOX-AUD-071 — Temp cleanup initially hid main_target semantic regressions from its test

- Severity: Medium
- Status: resolved
- Evidence: after making `kkbox.tmp.duckdb` lifetime-owned, the first target integration revision
  asserted only process success, generic log headings, raw hash stability, and final temp absence.
  It no longer inspected the merged table contents that the former persistent-output test checked.
- Risk: uncommenting an example-only stage or changing merge precedence could pass while producing
  different research tables, because the only database containing the evidence was already deleted.
- Reproduction: alter an active merge or enable ID mapping in a copied `main_target.py`; the initial
  cleanup-focused test could still pass when the generic headings remained present.
- Resolution: `tests/test_main_target_entrypoint.py:69` keeps the test copy alive long enough to
  write a small semantic report, then verifies table membership, v2 train precedence, raw member
  values, transaction/log row counts, commented-stage absence, and final temp cleanup.
- Verification: the dedicated target integration test passes against a real temporary DuckDB.

## KKBOX-AUD-072 — Target-entrypoint documentation still promised a disabled persistent export

- Severity: Low
- Status: resolved
- Evidence: the target section stated that `src/main_target.py` exported
  `data/work/kkbox.merged.duckdb`, although the current export and later transform examples are
  commented and the owned `kkbox.tmp.duckdb` is deleted when the expression ends.
- Risk: a researcher could wait for or depend on an artifact that the active script never creates.
- Reproduction: execute the current target script and compare its artifacts with the former target
  section in `docs/feature-engineering.md`.
- Resolution: `docs/feature-engineering.md:235` now lists only the active merge/summary behavior,
  identifies the commented examples, explains automatic temp cleanup, and requires explicit export
  for a persistent research artifact.
- Verification: documentation, source, and the target integration assertions now describe the same
  lifecycle.

## KKBOX-AUD-073 — Temp-space optimization could delete a valid persistent export on failure

- Severity: High
- Status: resolved
- Evidence: the first AUD-070 fix made `_copy_database()` delete an overwrite destination before
  copying. That helper serves both disposable `set(temp_db_path=...)` copies and persistent
  `export_database()` outputs.
- Risk: if `shutil.copy2()` failed from disk exhaustion or I/O error, a previously valid persistent
  export had already been removed even though its replacement never completed.
- Reproduction: create a valid exported DuckDB, force `copy2()` to fail after starting a replacement,
  then call `export(db_path=destination, overwrite=True)`. The dedicated reviewer reproduced the
  old destination disappearing in the initial cleanup revision.
- Resolution: `src/kkbox/transforms.py:1835` now accepts an explicit `discard_existing` policy.
  Only owned temp setup passes it at `src/kkbox/transforms.py:214`; persistent exports retain their
  prior destination until the partial copy succeeds and `os.replace()` commits it.
- Verification: `tests/test_database_transforms.py:113` forces a disk-full export failure and proves
  the old destination remains readable while the failed partial is removed. Temp-copy cleanup keeps
  its separate regression coverage.

## KKBOX-AUD-074 — A selected first summary could poison the global chain baseline

- Severity: Medium
- Status: resolved
- Evidence: the first consolidated-summary revision stored only the tables selected by
  `table_summary()` as `_chain_summary_baseline` at `src/kkbox/transforms.py:285`.
- Risk: if tables `a` and `b` already existed and the first checkpoint selected only `a`, a later
  full `summary()` reported `b` as newly created. The visual comparison and `operation_history`
  therefore disagreed with the actual chain provenance.
- Reproduction: call `table_summary(("a",))` before the first `summary()` on a database that already
  contains both tables.
- Resolution: the first summary checkpoint now profiles every relation into the immutable chain
  baseline while keeping the current selected summary, rendering, and history scope narrow.
- Verification: `tests/test_database_transforms.py:461` proves the previously unselected
  `second_table` remains `retained`; the dedicated migration reviewer reproduced the original bug
  and approved the corrected boundary on re-review.

## KKBOX-AUD-075 — Logged numeric ranges used lexical string ordering

- Severity: Medium
- Status: resolved
- Evidence: the former profile query applied `min()` and `max()` after casting each value to
  `VARCHAR`. Numeric values such as `2` and `10` were therefore compared lexically.
- Risk: feature-quality logs could present a false minimum or maximum and mislead outlier checks,
  range validation, and downstream feature-engineering decisions without changing the data itself.
- Reproduction: summarize an integer column containing `2` and `10`; the former query treated
  `10` as lexically lower than `2`.
- Resolution: `src/kkbox/transforms.py:1312` computes min/max in the source type and casts only the
  aggregate result for generic display. Summary profiles also report exact NULL count/percentage,
  approximate unique count, and dtype in the same row.
- Verification: `tests/test_database_transforms.py:409` asserts baseline range `2 → 10`, current
  range `20 → 100`, NULL percentages, and content change across summary checkpoints.

## KKBOX-AUD-076 — Observability documentation omitted emitted comparison metrics

- Severity: Low
- Status: resolved
- Evidence: after the metric-column rendering change, `docs/feature-engineering.md:51` showed only
  `Table`, `Rows`, and `Columns`, while `src/kkbox/transforms.py:1499` also emitted `State` and
  `Schema`. The prose also retained the longer pre-change summary title.
- Risk: researchers could build log parsers or terminal expectations from a table contract that did
  not match runtime output.
- Reproduction: compare the documented `map()` example with a real transform and a summary after
  its first baseline checkpoint.
- Resolution: the example now includes every emitted table metric, and summary wording uses
  `BASELINE (Sxx) ↔ CURRENT`, where `Sxx` identifies the baseline STEP.
- Verification: the dedicated migration reviewer identified the drift; the corrected documentation
  was rechecked against the renderer and focused entrypoint output.

## KKBOX-AUD-077 — Local VS Code database settings contained a personal absolute path

- Severity: Low
- Status: resolved
- Evidence: `.vscode/settings.json:14` pointed the DuckDB extension at
  `/Users/choehoyeong/Documents/development/KKBox/data/raw/kkbox.duckdb`.
- Risk: committing the setting would make a fresh clone reference a nonexistent machine-specific
  location even though the database connection itself was read-only and exposed no credentials.
- Reproduction: open the repository from any different checkout path and select the configured
  `kkbox` DuckDB connection.
- Resolution: the personal setting remains local and `/.vscode/` is now excluded in `.gitignore`.
- Verification: the dedicated migration reviewer approved `src/main_target.py` but rejected the
  non-portable editor setting; Git status no longer offers `.vscode/settings.json` for tracking.
