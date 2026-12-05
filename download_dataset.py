"""
Dataset downloader for the Crop Disease Detection and Advisory System.

Downloads real leaf images from the public PlantVillage dataset repository
(https://github.com/spMohanty/PlantVillage-Dataset) using Git sparse-checkout
so only the needed class folders are fetched without hitting API rate limits.

Usage:
    python download_dataset.py
    python download_dataset.py --max-per-class 400
    python download_dataset.py --all-classes --max-per-class 300
"""

import argparse
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List


REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
REPO_IMAGE_ROOT = "raw/color"

# 16 high-impact crop & disease classes across 5 major crops (Apple, Corn, Bell Pepper, Potato, Tomato)
CORE_CLASSES: List[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___healthy",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___healthy",
]

# Representative sample images to copy into static/samples/ (excluded from training set)
SAMPLE_CLASSES = [
    ("Tomato___Late_blight", "tomato_late_blight.jpg"),
    ("Tomato___Early_blight", "tomato_early_blight.jpg"),
    ("Tomato___healthy", "tomato_healthy.jpg"),
    ("Potato___Early_blight", "potato_early_blight.jpg"),
    ("Potato___healthy", "potato_healthy.jpg"),
    ("Corn_(maize)___Common_rust_", "corn_common_rust.jpg"),
    ("Apple___Apple_scab", "apple_scab.jpg"),
    ("Pepper,_bell___Bacterial_spot", "pepper_bacterial_spot.jpg"),
    ("Grape___Black_rot", "grape_black_rot.jpg"),
    ("Strawberry___Leaf_scorch", "strawberry_leaf_scorch.jpg"),
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def run_git(args: List[str], cwd: Path) -> None:
    """Execute a git command and raise a clear error if it fails."""
    result = subprocess.run(
        ["git"] + args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Git command failed: git {' '.join(args)}\n"
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )


def download_plantvillage(
    dataset_dir: Path,
    samples_dir: Path,
    all_classes: bool = False,
    max_per_class: int = 400,
    seed: int = 42,
) -> None:
    """Download PlantVillage images into dataset_dir and hold out sample test images."""
    random.seed(seed)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    target_paths = [REPO_IMAGE_ROOT] if all_classes else [
        f"{REPO_IMAGE_ROOT}/{cls}" for cls in CORE_CLASSES
    ]

    with tempfile.TemporaryDirectory(prefix="plantvillage_") as tmp:
        tmp_path = Path(tmp)
        repo_dir = tmp_path / "PlantVillage-Dataset"

        print(f"Cloning PlantVillage metadata (sparse) from {REPO_URL} ...")
        run_git(
            [
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                REPO_URL,
                str(repo_dir),
            ],
            cwd=tmp_path,
        )

        print(
            "Fetching "
            + ("all 38 PlantVillage classes" if all_classes else f"{len(CORE_CLASSES)} core crop classes")
            + " ..."
        )
        run_git(["sparse-checkout", "set", "--no-cone"] + target_paths, cwd=repo_dir)

        source_root = repo_dir / "raw" / "color"
        if not source_root.exists():
            raise FileNotFoundError(f"Expected directory not found: {source_root}")

        class_dirs = sorted([d for d in source_root.iterdir() if d.is_dir()])
        if not class_dirs:
            raise RuntimeError("No class directories found after sparse checkout.")

        total_copied = 0
        sample_lookup = dict(SAMPLE_CLASSES)

        for class_dir in class_dirs:
            cls_name = class_dir.name
            images = [
                f
                for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ]
            random.shuffle(images)

            # Hold out 1 unseen image for static/samples/ if this class is in SAMPLE_CLASSES
            if cls_name in sample_lookup and len(images) > 1:
                sample_src = images.pop(0)
                sample_dst = samples_dir / sample_lookup[cls_name]
                shutil.copy2(sample_src, sample_dst)

            selected = images[:max_per_class] if max_per_class > 0 else images
            dest_cls_dir = dataset_dir / cls_name
            if dest_cls_dir.exists():
                shutil.rmtree(dest_cls_dir)
            dest_cls_dir.mkdir(parents=True, exist_ok=True)

            for img_path in selected:
                shutil.copy2(img_path, dest_cls_dir / img_path.name)

            total_copied += len(selected)
            print(f"  [OK] {cls_name:<45} {len(selected):>4} images")

        print(f"\nDataset ready at: {dataset_dir.resolve()}")
        print(f"Total classes: {len(class_dirs)}, Total images: {total_copied}")
        print(f"Unseen sample test images saved in: {samples_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PlantVillage crop disease dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Destination folder for class subdirectories (default: dataset)",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("static") / "samples",
        help="Destination folder for unseen sample test images (default: static/samples)",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Download all 38 PlantVillage classes instead of the 16 core classes.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=400,
        help="Maximum number of images per class (0 = all available, default: 400).",
    )
    args = parser.parse_args()

    download_plantvillage(
        dataset_dir=args.dataset_dir,
        samples_dir=args.samples_dir,
        all_classes=args.all_classes,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
