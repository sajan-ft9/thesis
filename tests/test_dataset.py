"""Tests for dataset scanning, splitting, integrity checks and loaders."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from src.dataset import (
    build_dataloaders,
    class_distribution,
    find_duplicates,
    scan_split,
    stratified_split,
    validate_dataset,
    verify_no_leakage,
)


def test_scan_split_finds_labeled_images(synthetic_root: Path) -> None:
    samples = scan_split(synthetic_root / "train")
    assert len(samples) == 32  # 16 per class
    labels = {label for _, label in samples}
    assert labels == {0, 1}


def test_class_distribution(synthetic_root: Path) -> None:
    dist = class_distribution(scan_split(synthetic_root / "train"))
    assert dist == {"Normal": 16, "Pneumonia": 16}


def test_stratified_split_is_disjoint_and_balanced(synthetic_root: Path) -> None:
    samples = scan_split(synthetic_root / "train")
    train, val = stratified_split(samples, val_split=0.25, seed=42)
    assert len(val) == 8 and len(train) == 24
    assert set(p for p, _ in train).isdisjoint(p for p, _ in val)
    assert class_distribution(val) == {"Normal": 4, "Pneumonia": 4}


def test_find_duplicates_detects_copy(synthetic_root: Path, tmp_path: Path) -> None:
    samples = scan_split(synthetic_root / "train")
    original = samples[0][0]
    dup = tmp_path / "dup.png"
    shutil.copy(original, dup)
    dups = find_duplicates(samples + [(str(dup), samples[0][1])])
    assert any(str(dup) in paths for paths in dups.values())


def test_verify_no_leakage(synthetic_root: Path) -> None:
    samples = scan_split(synthetic_root / "train")
    train, val = stratified_split(samples, 0.25, 42)
    clean = verify_no_leakage({"train": train, "val": val})
    assert clean["clean"] is True
    leaked = verify_no_leakage({"train": train, "val": train[:2] + val})
    assert leaked["clean"] is False
    assert leaked["path_leaks"]


def test_build_dataloaders_shapes(cfg) -> None:
    bundle = build_dataloaders(cfg, drop_last=False)
    imgs, labels = next(iter(bundle.train_loader))
    assert imgs.shape[1:] == (3, cfg.data.img_size, cfg.data.img_size)
    assert imgs.dtype == torch.float32
    assert labels.dtype == torch.float32


def test_validate_dataset_report(cfg) -> None:
    report = validate_dataset(cfg)
    assert report["leakage"]["clean"] is True
    assert set(report["split_sizes"]) == {"train", "val", "test"}


# --- Patient-level grouping (original Kermany filenames) -------------------------

from src.dataset import exclude_patients, patient_id  # noqa: E402


def test_patient_id_parses_original_kermany_names() -> None:
    assert patient_id("x/PNEUMONIA/person1234_bacteria_5678.jpeg") == "bacteria1234"
    assert patient_id("x/PNEUMONIA/person7_virus_12.jpeg") == "virus7"
    # bacteria and virus are separate numbering namespaces (different children)
    assert patient_id("a/person1_bacteria_1.jpeg") != patient_id("b/person1_virus_6.jpeg")
    assert patient_id("x/NORMAL/IM-0115-0001.jpeg") == "im115"
    assert patient_id("x/NORMAL/NORMAL2-IM-1427-0001.jpeg") == "normal2im1427"
    assert patient_id("x/NORMAL/IM-0427-0001-0002.jpeg") == "im427"
    assert patient_id("x/NORMAL/normal_0001.jpeg") is None  # synthetic / renamed -> no ID


def _fake_patient_samples() -> list[tuple[str, int]]:
    samples = []
    for p in range(40):  # 40 pneumonia patients, 1-3 images each
        for k in range(1 + p % 3):
            samples.append((f"P/person{p}_bacteria_{p * 10 + k}.jpeg", 1))
    for p in range(20):  # 20 normal patients, 1-2 images each
        for k in range(1 + p % 2):
            samples.append((f"N/IM-{p:04d}-{k + 1:04d}.jpeg", 0))
    return samples


def test_grouped_split_keeps_patients_on_one_side() -> None:
    samples = _fake_patient_samples()
    train, val = stratified_split(samples, 0.2, seed=0, group_by_patient=True)
    assert len(train) + len(val) == len(samples)
    train_p = {patient_id(p) for p, _ in train}
    val_p = {patient_id(p) for p, _ in val}
    assert train_p.isdisjoint(val_p)
    assert {lbl for _, lbl in val} == {0, 1}  # still stratified: both classes in val


def test_verify_no_leakage_flags_patient_overlap() -> None:
    a = [("P/person1_bacteria_1.jpeg", 1)]
    b = [("P/person1_bacteria_2.jpeg", 1)]  # different file, same patient
    report = verify_no_leakage({"train": a, "test": b}, by_content=False)
    assert report["patient_leaks"] == {"train|test": ["bacteria1"]}
    assert report["clean"] is False


def test_exclude_patients_drops_only_overlapping_patients() -> None:
    pool = [("P/person1_bacteria_1.jpeg", 1), ("P/person2_virus_3.jpeg", 1), ("N/x.jpeg", 0)]
    test = [("P/person1_bacteria_9.jpeg", 1)]
    kept, removed = exclude_patients(pool, test)
    assert removed == ["P/person1_bacteria_1.jpeg"]
    assert ("P/person2_virus_3.jpeg", 1) in kept and ("N/x.jpeg", 0) in kept
