"""group_ids of head_neck_cancer and bacteria_identification, checked on small stand-ins of the source files."""
import numpy as np
import pytest

from raman_data.loaders.LoaderTools import LoaderTools
from raman_data.loaders.MiscLoader import MiscLoader
from raman_data.loaders.ZenodoLoader import ZenodoLoader


def test_head_neck_group_is_the_subject(tmp_path):
    data = tmp_path / "7044324" / "Raw data" / "Data"
    folders = {("Fig 3", "Plasma", "Cancer spectra"): (272, "plasma"), ("S3", "Plasma", "Non-cancer spectra"): (277, "plasma"),
               ("Fig 3", "Saliva", "Cancer spectra"): (272, "saliva"), ("S3", "Saliva", "Non-cancer spectra"): (277, "saliva")}
    for parts, (subject, fluid) in folders.items():
        folder = data.joinpath(*parts)
        folder.mkdir(parents=True)
        (folder / f"{subject}_{fluid}_dry_spontaneous_60X_65mW_30sec_spotcombined.txt").write_text("100,1\n101,2\n102,3\n")

    spectra, _, targets, class_names, group_ids = ZenodoLoader.DATASETS["head_neck_cancer"].loader(str(tmp_path))

    assert len(spectra) == len(targets) == len(group_ids) == 4
    # plasma and saliva of one person share the group although their classes differ
    assert group_ids.tolist() == ["272", "277", "272", "277"]
    assert len(class_names) == 4


def _write_bacteria(root, patients_2018_labels):
    data = root / "bacteria_identification" / "bacteria_identification"
    data.mkdir(parents=True)
    arrays = {"finetune": [0, 1], "reference": [0, 0, 1], "test": [0, 1],
              "2018clinical": np.repeat(patients_2018_labels, 400), "2019clinical": np.repeat([1, 0], 100)}
    for name, labels in arrays.items():
        labels = np.asarray(labels)
        np.save(data / f"X_{name}.npy", np.zeros((len(labels), 3)))
        np.save(data / f"y_{name}.npy", labels)


def test_bacteria_groups_are_samples_and_patients(tmp_path, monkeypatch):
    _write_bacteria(tmp_path, [0, 0, 1])
    monkeypatch.setattr(LoaderTools, "get_cache_root", lambda *_: str(tmp_path))

    spectra, _, targets, _, group_ids = MiscLoader._load_csho33_bacteria(str(tmp_path))

    assert len(spectra) == len(targets) == len(group_ids) == 2 + 3 + 2 + 1200 + 200
    assert group_ids[:7].tolist() == ["finetune-0", "finetune-1", "reference-0", "reference-0", "reference-1",
                                      "test-0", "test-1"]
    assert group_ids[[7, 406, 407, 807, 1207, 1307]].tolist() == [
        "2018clinical-0", "2018clinical-0", "2018clinical-1", "2018clinical-2", "2019clinical-0", "2019clinical-1"]
    # every group holds one class
    assert all(len(set(targets[group_ids == g])) == 1 for g in set(group_ids))


def test_bacteria_rejects_patient_blocks_of_mixed_class(tmp_path, monkeypatch):
    _write_bacteria(tmp_path, [0, 1])
    data = tmp_path / "bacteria_identification" / "bacteria_identification"
    labels = np.load(data / "y_2018clinical.npy")
    np.save(data / "y_2018clinical.npy", np.roll(labels, 1))
    monkeypatch.setattr(LoaderTools, "get_cache_root", lambda *_: str(tmp_path))

    with pytest.raises(ValueError, match="blocks of 400"):
        MiscLoader._load_csho33_bacteria(str(tmp_path))
