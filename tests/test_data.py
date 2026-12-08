import pytest

from clickwise.data import STATES, Sample, list_datasets, load, register_dataset


def test_load_reads_the_public_layout(dataset):
    samples = load(dataset)
    assert [s.state for s in samples] == list(STATES)
    assert samples[0].target_box == (100, 100, 200, 200) and samples[1].target_box is None
    assert samples[0].image == dataset / "images/screen.png" and samples[0].meta["platform"] == "ubuntu"


def test_missing_dataset_and_unknown_adapter_fail_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
    with pytest.raises(KeyError):
        load(tmp_path, dataset="unknown")


def test_dataset_adapters_register_by_name(tmp_path):
    @register_dataset("two-screens")
    def _load(root, split):
        return [
            Sample(f"x{i}", "Click OK.", root / "a.png", 100, 100, "actionable", (0, 0, 10, 10), split)
            for i in range(2)
        ]

    assert "two-screens" in list_datasets() and len(load(tmp_path, "any", "two-screens")) == 2
