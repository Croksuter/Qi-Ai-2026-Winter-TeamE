from kkbox.config import PipelineConfig, RawConfig


def test_raw_config_has_all_archives() -> None:
    config = RawConfig.load()

    assert len(config.sources) == 9
    assert config.source("user_logs").expected_rows == 392_106_543
    assert config.source("train").output == "train.parquet"
    assert config.database_path.name == "kkbox.duckdb"
    assert len(config.database_sources) == 9
    assert set(config.database_sources) == {source.name for source in config.sources}
    assert "sample_submission_zero" in config.database_sources
    assert "sample_submission_v2" in config.database_sources


def test_pipeline_uses_raw_duckdb_tables() -> None:
    config = PipelineConfig.load()

    assert config.raw_db.name == "kkbox.duckdb"
    assert config.inputs["raw_train_v1"] == "train"
    assert all(not name.endswith(".parquet") for name in config.inputs.values())
    assert config.version_pairs["train"] == ("raw_train_v1", "raw_train_v2")
    assert config.expected_rows == 650_419
