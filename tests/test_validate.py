"""Dataset integrity, SHA-256 checksum, and verified-facts tests."""

from src.config import DATA_PATH, EXPECTED_SHA256, ROOT_DATA_PATH
from src.validate import load_and_validate_data, verify_checksum


def test_checksum_unchanged():
    digest = verify_checksum(DATA_PATH, EXPECTED_SHA256)
    assert digest == EXPECTED_SHA256
    if ROOT_DATA_PATH.exists():
        assert verify_checksum(ROOT_DATA_PATH, EXPECTED_SHA256) == EXPECTED_SHA256


def test_verified_dataset_facts():
    df, summary = load_and_validate_data(DATA_PATH)
    assert summary["rows"] == 20000
    assert summary["columns"] == 27
    assert summary["missing_values"] == 0
    assert summary["duplicate_rows"] == 0
    assert summary["negative_disposable_income_rows"] == 112
    assert summary["max_accounting_identity_diff"] < 1e-6
    assert abs(summary["rent_ratios_by_tier"]["Tier_1"]["mean"] - 0.30) < 1e-9
    assert abs(summary["rent_ratios_by_tier"]["Tier_2"]["mean"] - 0.20) < 1e-9
    assert abs(summary["rent_ratios_by_tier"]["Tier_3"]["mean"] - 0.15) < 1e-9
    assert len(df) == 20000
