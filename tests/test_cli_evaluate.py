import pytest
from sadg.cli import main
from sadg.io import write_json, write_rows, read_json
from sadg.synthetic import write_synthetic_dataset


def test_external_prediction_cli_checks_split_and_keeps_synthetic_flag(tmp_path):
    data = write_synthetic_dataset(tmp_path / "data", count=16, seed=88)
    ids = [f"synthetic-88-{i:05d}" for i in range(16)]
    split = {"protocol": "random", "train": ids[:8], "validation": ids[8:12], "test": ids[12:]}
    write_json(tmp_path / "split.json", split)
    for role, positions in (("validation", range(8, 12)), ("test", range(12, 16))):
        write_rows(tmp_path / f"{role}.jsonl", [{"apk_id": ids[i], "label": i % 2, "logit": 2 * (i % 2) - 1.} for i in positions])
    arguments = ["evaluate", str(tmp_path / "validation.jsonl"), str(tmp_path / "test.jsonl"), str(tmp_path / "result.json"),
                 "--dataset", str(data), "--split", str(tmp_path / "split.json")]
    main(arguments)
    assert read_json(tmp_path / "result.json")["synthetic"] is True
    write_rows(tmp_path / "test.jsonl", [{"apk_id": ids[12], "label": 0, "logit": 0.}])
    with pytest.raises(ValueError, match="identities differ"):
        main(arguments)
