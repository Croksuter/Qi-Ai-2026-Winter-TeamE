"""KKBox databases, end to end: raw -> retyped -> cohort -> ML feature stages.

Every stage lives in its own module under ``src/steps/`` and lands in its own
database under ``data/``:

    msnoMap.kkbox.duckdb                        the integer id domain, alone
    retyped.kkbox.duckdb                        decoded, restricted to usable members
    cutoff-XXXX.cohortKaggle.kkbox.duckdb       one per competition cutoff
    cutoff-XXXX.rawfeature.kkbox.duckdb         observed values validated
    cutoff-XXXX.engineeredFeature.kkbox.duckdb  the 34 statistical features
    cutoff-XXXX.sequential.kkbox.duckdb         the sequences and their 16 features
    cutoff-XXXX.extendedFeature.kkbox.duckdb    34 + 12 restored + 16 sequential

plus the training parquets under ``data/processed/``. The hash -> integer id
mapping exists in exactly one place — msnoMap — and every other database
carries integer ids only. Each cohort database carries exactly one label:
its own cutoff's, folded into ``members.churn`` (``is_churn`` downstream).
No other cutoff's label survives anywhere past retyped; to reimpose the first
study's narrower cohort, join retyped's churn table and require
``cutoff_0131 = 0``.

Each step is content-addressed: its digest covers the step's source file,
``steps/common.py``, its declared module dependencies, the call arguments and
the digests of the steps it consumes. Every output carries a ``.hash``
sidecar; with ``SKIP_UNCHANGED = True`` a step whose outputs already match its
digest is skipped, so an edit to one step rebuilds that step and everything
downstream of it — nothing else.

The three cutoffs share one clock: the cutoff is the last observable day for
transactions and logs alike, the anchor (the labeller's last history
transaction) must expire in the following target month, and the label is
whether the member re-subscribed within 30 days after that expiry — strictly
after the cutoff, so no feature can see it. The April cohort's labels were
never released, so it stops at its cohort database as material for the third
study.

Run it directly; it takes no arguments.

    python src/main.py
"""

import steps
from steps import cohort, common, engineered_feature, extended_feature, msnomap, retype, sequential
from steps import rawfeature as rawfeature_step

# Skip any step whose outputs already carry the digest of exactly this code
# and these arguments. Flip to False to force a full rebuild.
SKIP_UNCHANGED = True

DATA_DIR = common.DATA_DIR
RAW_DB = common.RAW_DB
MSNOMAP_DB = DATA_DIR / "msnoMap.kkbox.duckdb"
RETYPED_DB = DATA_DIR / "retyped.kkbox.duckdb"

# The cutoffs whose labels were released continue into the feature stages:
# history cutoff, target month, the retyped churn column carrying the label,
# and the filename tag. The April cutoff has no labels to hold a contract
# against, so it stops at its cohort database.
COHORTS = (
    ("2017-01-31", "cutoff_0131", "0131"),
    ("2017-02-28", "cutoff_0228", "0228"),
    ("2017-03-31", "cutoff_0331", "0331"),
)
FEATURE_COHORTS = (
    ("2017-01-31", "2017-02-01", "2017-02-28", "0131"),
    ("2017-02-28", "2017-03-01", "2017-03-31", "0228"),
)


def cohort_db(tag: str):
    return DATA_DIR / f"cutoff-{tag}.cohortKaggle.kkbox.duckdb"


def stage_db(stage: str, tag: str):
    return DATA_DIR / f"cutoff-{tag}.{stage}.kkbox.duckdb"


def feature_parquet(tag: str, *, extended: bool = False):
    stage = "extendedFeature" if extended else "engineeredFeature"
    return common.PROCESSED_DIR / f"cutoff-{tag}.{stage}.parquet"


msnomap_hash = steps.run(
    msnomap,
    {"raw_db": RAW_DB, "out_db": MSNOMAP_DB},
    outputs=(MSNOMAP_DB,),
    skip_unchanged=SKIP_UNCHANGED,
)

retyped_hash = steps.run(
    retype,
    {"raw_db": RAW_DB, "msnomap_db": MSNOMAP_DB, "out_db": RETYPED_DB, "upstream": msnomap_hash},
    outputs=(RETYPED_DB,),
    skip_unchanged=SKIP_UNCHANGED,
)

cohort_hashes: dict[str, str] = {}
for cutoff, label_column, tag in COHORTS:
    cohort_hashes[tag] = steps.run(
        cohort,
        {
            "retyped_db": RETYPED_DB,
            "out_db": cohort_db(tag),
            "cutoff": cutoff,
            "label_column": label_column,
            "tag": tag,
            "upstream": retyped_hash,
        },
        outputs=(cohort_db(tag),),
        skip_unchanged=SKIP_UNCHANGED,
    )

for cutoff, target_start, target_end, tag in FEATURE_COHORTS:
    rawfeature_hash = steps.run(
        rawfeature_step,
        {
            "cohort_db": cohort_db(tag),
            "out_db": stage_db("rawfeature", tag),
            "tag": tag,
            "upstream": cohort_hashes[tag],
        },
        outputs=(stage_db("rawfeature", tag),),
        skip_unchanged=SKIP_UNCHANGED,
    )

    engineered_hash = steps.run(
        engineered_feature,
        {
            "rawfeature_db": stage_db("rawfeature", tag),
            "out_db": stage_db("engineeredFeature", tag),
            "parquet": feature_parquet(tag),
            "cutoff": cutoff,
            "target_start": target_start,
            "target_end": target_end,
            "tag": tag,
            "upstream": rawfeature_hash,
        },
        outputs=(stage_db("engineeredFeature", tag), feature_parquet(tag)),
        skip_unchanged=SKIP_UNCHANGED,
    )

    sequential_hash = steps.run(
        sequential,
        {
            "engineered_db": stage_db("engineeredFeature", tag),
            "out_db": stage_db("sequential", tag),
            "cutoff": cutoff,
            "tag": tag,
            "upstream": engineered_hash,
        },
        outputs=(stage_db("sequential", tag),),
        skip_unchanged=SKIP_UNCHANGED,
    )

    steps.run(
        extended_feature,
        {
            "engineered_db": stage_db("engineeredFeature", tag),
            "sequential_db": stage_db("sequential", tag),
            "out_db": stage_db("extendedFeature", tag),
            "parquet": feature_parquet(tag, extended=True),
            "tag": tag,
            "upstream": f"{engineered_hash}/{sequential_hash}",
        },
        outputs=(stage_db("extendedFeature", tag), feature_parquet(tag, extended=True)),
        skip_unchanged=SKIP_UNCHANGED,
        deps=(engineered_feature, sequential),
    )
