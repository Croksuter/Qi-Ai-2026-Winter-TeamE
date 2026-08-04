from kkbox.config import PipelineConfig, RawConfig


def test_raw_config_has_all_archives() -> None:
    config = RawConfig.load()

    assert len(config.sources) == 9
    assert config.source("user_logs").expected_rows == 392_106_543
    assert config.source("train").output == "train.parquet"


def test_pipeline_uses_raw_parquet() -> None:
    config = PipelineConfig.load()

    assert config.inputs["raw_train_v1"] == "train.parquet"
    assert all(name.endswith(".parquet") for name in config.inputs.values())
    assert config.version_pairs["train"] == ("raw_train_v1", "raw_train_v2")
    assert config.expected_rows == 650_419
