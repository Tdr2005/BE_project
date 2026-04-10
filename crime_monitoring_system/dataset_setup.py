"""
dataset_setup.py – Google Drive / Colab Dataset Manager

Handles 3 storage strategies:
  1. Google Colab + Drive (RECOMMENDED for training)
  2. Local folder (for inference / deployment)
  3. Kaggle API direct download

Usage:
  # In Colab:
  !python dataset_setup.py --source drive --drive-root "/content/drive/MyDrive/CMS_Datasets"

  # Local:
  python dataset_setup.py --source local --local-root "datasets"

  # Kaggle download:
  python dataset_setup.py --source kaggle
"""

import os
import sys
import shutil
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
LOCAL_DATASETS = BASE_DIR / "datasets"


# ─────────────────────────────────────────────────────────
# Google Drive Mounting (Colab)
# ─────────────────────────────────────────────────────────
def mount_google_drive():
    """Mount Google Drive in Colab. No-op if already mounted or not in Colab."""
    try:
        from google.colab import drive
        if not os.path.ismount("/content/drive"):
            drive.mount("/content/drive")
            logger.info("Google Drive mounted at /content/drive")
        else:
            logger.info("Google Drive already mounted")
        return True
    except ImportError:
        logger.info("Not running in Colab – skipping Drive mount")
        return False


# ─────────────────────────────────────────────────────────
# Symlink Strategy: Drive ↔ Local
# ─────────────────────────────────────────────────────────
def link_drive_datasets(drive_root: str):
    """
    Create symlinks from local datasets/ folders to Google Drive folders.
    This way all training scripts work unchanged – they read from datasets/
    but the actual data lives on Drive.

    Expected Drive structure:
      {drive_root}/
        weapons/
          images/train/  *.jpg
          images/val/    *.jpg
          labels/train/  *.txt
          labels/val/    *.txt
          dataset.yaml
        violence/
          violent/       *.jpg
          nonviolent/    *.jpg
        faces/
          0/  1/  2/  ...  (person folders with images + label.txt)
    """
    drive_path = Path(drive_root)
    if not drive_path.exists():
        logger.error(f"Drive path does not exist: {drive_root}")
        logger.info(f"Please create this folder on your Drive first and upload datasets there.")
        return False

    # Map: local_subfolder → drive_subfolder
    links = {
        "weapons": "weapons",
        "violence": "violence",
        "faces": "faces",
    }

    for local_name, drive_name in links.items():
        local_path = LOCAL_DATASETS / local_name
        drive_dataset = drive_path / drive_name

        if not drive_dataset.exists():
            logger.warning(f"Drive folder not found: {drive_dataset} — skipping")
            continue

        # Remove existing local folder/link
        if local_path.is_symlink():
            local_path.unlink()
        elif local_path.exists():
            # Backup existing synthetic data
            backup = LOCAL_DATASETS / f"{local_name}_synthetic_backup"
            if not backup.exists():
                shutil.move(str(local_path), str(backup))
                logger.info(f"Backed up synthetic {local_name} to {backup.name}")
            else:
                shutil.rmtree(str(local_path))

        # Create symlink: datasets/weapons → /content/drive/.../weapons
        os.symlink(str(drive_dataset), str(local_path))
        file_count = sum(1 for _ in drive_dataset.rglob("*") if _.is_file())
        logger.info(f"Linked: datasets/{local_name} → {drive_dataset}  ({file_count} files)")

    return True


# ─────────────────────────────────────────────────────────
# Copy Strategy: Drive → Local (for faster training)
# ─────────────────────────────────────────────────────────
def copy_drive_to_local(drive_root: str):
    """
    Copy datasets from Drive to local /content/ for faster I/O during training.
    Colab local disk is SSD and much faster than Drive for random reads.
    """
    drive_path = Path(drive_root)
    if not drive_path.exists():
        logger.error(f"Drive path does not exist: {drive_root}")
        return False

    for folder in ["weapons", "violence", "faces"]:
        src = drive_path / folder
        dst = LOCAL_DATASETS / folder

        if not src.exists():
            logger.warning(f"Source not found: {src} — skipping")
            continue

        if dst.exists():
            shutil.rmtree(str(dst))

        logger.info(f"Copying {src} → {dst} ...")
        shutil.copytree(str(src), str(dst))
        file_count = sum(1 for _ in dst.rglob("*") if _.is_file())
        logger.info(f"Copied {folder}: {file_count} files")

    return True


# ─────────────────────────────────────────────────────────
# Kaggle API Download
# ─────────────────────────────────────────────────────────
def download_from_kaggle():
    """
    Download recommended datasets using Kaggle API.
    Requires: pip install kaggle + kaggle.json API key configured.
    """
    try:
        import subprocess

        datasets = {
            "weapons": "salmaneunus/weapon-detection-for-yolov5",
            "violence": "mrsimple07/violence-vs-non-violence-11k-images-dataset",
            "faces": "kasikrit/att-database-of-faces",
        }

        for name, kaggle_id in datasets.items():
            dest = str(LOCAL_DATASETS / name)
            os.makedirs(dest, exist_ok=True)
            logger.info(f"Downloading {name} from Kaggle: {kaggle_id} ...")
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", kaggle_id, "-p", dest, "--unzip"],
                check=True,
            )
            logger.info(f"Downloaded {name} → {dest}")

        return True
    except FileNotFoundError:
        logger.error(
            "Kaggle CLI not found. Install with: pip install kaggle\n"
            "Then place your kaggle.json API key in ~/.kaggle/"
        )
        return False
    except Exception as e:
        logger.error(f"Kaggle download failed: {e}")
        return False


# ─────────────────────────────────────────────────────────
# Verify Dataset Structure
# ─────────────────────────────────────────────────────────
def verify_datasets():
    """Check that datasets are properly structured for training."""
    print("\n" + "=" * 60)
    print("  DATASET VERIFICATION")
    print("=" * 60)

    checks = {
        "Weapons (train images)": LOCAL_DATASETS / "weapons" / "images" / "train",
        "Weapons (train labels)": LOCAL_DATASETS / "weapons" / "labels" / "train",
        "Weapons (val images)":   LOCAL_DATASETS / "weapons" / "images" / "val",
        "Weapons (dataset.yaml)": LOCAL_DATASETS / "weapons" / "dataset.yaml",
        "Violence (violent)":     LOCAL_DATASETS / "violence" / "violent",
        "Violence (nonviolent)":  LOCAL_DATASETS / "violence" / "nonviolent",
        "Faces (root)":           LOCAL_DATASETS / "faces",
    }

    all_ok = True
    for label, path in checks.items():
        if path.exists():
            if path.is_dir():
                count = sum(1 for f in path.iterdir() if f.is_file())
                status = f"✅  {count} files"
            else:
                status = "✅  exists"
        else:
            status = "❌  MISSING"
            all_ok = False
        print(f"  {label:30s}  {status}")

    if all_ok:
        print("\n  ✅ All datasets ready! Run:  python train_all.py")
    else:
        print("\n  ⚠  Some datasets missing. See REAL_DATASETS_GUIDE.txt")

    print("=" * 60 + "\n")
    return all_ok


# ─────────────────────────────────────────────────────────
# Print Drive folder setup instructions
# ─────────────────────────────────────────────────────────
def print_drive_setup_instructions():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║           GOOGLE DRIVE DATASET SETUP INSTRUCTIONS               ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Step 1: Create this folder on your Google Drive:                ║
║          My Drive / CMS_Datasets /                               ║
║                                                                  ║
║  Step 2: Upload datasets into this structure:                    ║
║                                                                  ║
║    CMS_Datasets/                                                 ║
║    ├── weapons/                                                  ║
║    │   ├── images/                                               ║
║    │   │   ├── train/   ← put training .jpg images here          ║
║    │   │   └── val/     ← put validation .jpg images here        ║
║    │   ├── labels/                                               ║
║    │   │   ├── train/   ← put YOLO .txt labels here              ║
║    │   │   └── val/     ← put YOLO .txt labels here              ║
║    │   └── dataset.yaml ← copy from project (already created)    ║
║    ├── violence/                                                 ║
║    │   ├── violent/     ← put violent frame images here           ║
║    │   └── nonviolent/  ← put non-violent frame images here      ║
║    └── faces/                                                    ║
║        ├── 0/           ← person 0 images + label.txt            ║
║        ├── 1/           ← person 1 images + label.txt            ║
║        └── ...                                                   ║
║                                                                  ║
║  Step 3: In Google Colab, run:                                   ║
║                                                                  ║
║    from google.colab import drive                                ║
║    drive.mount('/content/drive')                                 ║
║                                                                  ║
║    !python dataset_setup.py --source drive \\                     ║
║        --drive-root "/content/drive/MyDrive/CMS_Datasets"        ║
║                                                                  ║
║  Step 4: Train:                                                  ║
║    !python train_all.py                                          ║
║                                                                  ║
║  TIPS:                                                           ║
║  • Use --copy for faster training (copies Drive→local SSD)       ║
║  • Use --link for large datasets (saves disk, slightly slower)   ║
║  • After training, models are saved to models/ (local)           ║
║  • Download trained models from Colab to keep them               ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
""")


# ─────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CMS Dataset Manager")
    parser.add_argument(
        "--source", choices=["drive", "local", "kaggle", "verify"],
        default="verify",
        help="Dataset source: drive (Google Drive), local (already in datasets/), "
             "kaggle (download via API), verify (check current setup)"
    )
    parser.add_argument(
        "--drive-root",
        default="/content/drive/MyDrive/CMS_Datasets",
        help="Google Drive folder path (after mounting)"
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy from Drive to local (faster I/O) instead of symlink"
    )
    parser.add_argument(
        "--instructions", action="store_true",
        help="Print Drive folder setup instructions"
    )
    args = parser.parse_args()

    if args.instructions:
        print_drive_setup_instructions()
        sys.exit(0)

    if args.source == "drive":
        mounted = mount_google_drive()
        if args.copy:
            logger.info("Strategy: COPY (Drive → Local SSD for fast I/O)")
            copy_drive_to_local(args.drive_root)
        else:
            logger.info("Strategy: SYMLINK (datasets/ points to Drive)")
            link_drive_datasets(args.drive_root)
        verify_datasets()

    elif args.source == "kaggle":
        download_from_kaggle()
        verify_datasets()

    elif args.source == "local":
        logger.info("Using local datasets/ folder as-is")
        verify_datasets()

    elif args.source == "verify":
        verify_datasets()
