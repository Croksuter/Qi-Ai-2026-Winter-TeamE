from dataclasses import replace
from pathlib import Path

import pytest

from kkbox.config import RawConfig
from kkbox.raw import RawDataError, validate_raw_documentation


def _documented_config(tmp_path: Path) -> RawConfig:
    config = replace(RawConfig.load(), raw_dir=tmp_path)
    names = [Path(source.member).name for source in config.sources]
    (tmp_path / "DATA.md").write_text(
        "\n".join(
            [*names, "member.csv was legacy wording", "members.csv replaces members_v3.csv"]
        ),
        encoding="utf-8",
    )
    (tmp_path / "OVERVIEW.md").write_text("KKBox source overview", encoding="utf-8")
    return config


def test_raw_documentation_matches_all_configured_members(tmp_path: Path) -> None:
    config = _documented_config(tmp_path)

    result = validate_raw_documentation(config)

    assert result["status"] == "matched"
    assert len(result["expected_csv_members"]) == 9


def test_absent_raw_documentation_does_not_block_clean_checkout(tmp_path: Path) -> None:
    config = replace(RawConfig.load(), raw_dir=tmp_path)

    result = validate_raw_documentation(config)

    assert result["status"] == "not_present"
    assert result["documents"] == []


def test_raw_documentation_mismatch_fails_with_audit_instruction(tmp_path: Path) -> None:
    config = _documented_config(tmp_path)
    data_doc = tmp_path / "DATA.md"
    data_doc.write_text(
        data_doc.read_text(encoding="utf-8").replace("user_logs_v2.csv", ""),
        encoding="utf-8",
    )

    with pytest.raises(RawDataError, match="AUDIT.md"):
        validate_raw_documentation(config)
