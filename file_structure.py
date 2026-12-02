#!/usr/bin/env python3
import json
from pathlib import Path
import shutil

from yolo_labels import yolo_label_lines

def convert_masks_to_yolo(masks_json, images_root, out_root="plants_yolo_dataset", train_ratio=0.8):
    masks_json = Path(masks_json)
    images_root = Path(images_root)
    out_root = Path(out_root)

    with open(masks_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries_by_filename = {}
    for entry in data.get("images", [data]):
        reference_image = entry.get("reference_image")
        if reference_image and entry.get("polygons"):
            # Older versions could append duplicate entries for the same image.
            entries_by_filename[Path(reference_image).name] = entry
    if not entries_by_filename:
        print("No image masks found in masks.json")
        return

    # Make YOLO folders
    img_train = out_root / "images" / "train"
    img_val   = out_root / "images" / "val"
    lbl_train = out_root / "labels" / "train"
    lbl_val   = out_root / "labels" / "val"
    for p in [img_train, img_val, lbl_train, lbl_val]:
        p.mkdir(parents=True, exist_ok=True)

    # YOLO can reuse cached coordinates when the replacement labels have the same size.
    for split in (lbl_train, lbl_val):
        split.with_suffix(".cache").unlink(missing_ok=True)

    total = len(entries_by_filename)
    train_cut = int(total * train_ratio)
    print(f"Total images: {total}. Train: {train_cut}, Val: {total - train_cut}")

    for idx, (filename, entry) in enumerate(entries_by_filename.items()):
        img_path = images_root / filename

        if not img_path.exists():
            print(f"[WARN] Missing image: {img_path}")
            continue

        # Decide split
        if idx < train_cut:
            img_out_dir = img_train
            lbl_out_dir = lbl_train
            previous_img_dir = img_val
            previous_lbl_dir = lbl_val
            split_name = "train"
        else:
            img_out_dir = img_val
            lbl_out_dir = lbl_val
            previous_img_dir = img_train
            previous_lbl_dir = lbl_train
            split_name = "val"

        stem = img_path.stem
        label_path = lbl_out_dir / f"{stem}.txt"
        lines = yolo_label_lines(img_path, entry)

        if not lines:
            continue

        # Copy the image into YOLO structure
        shutil.copy2(img_path, img_out_dir / filename)

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        # Appending photos can move the split boundary on the next export.
        (previous_img_dir / filename).unlink(missing_ok=True)
        (previous_lbl_dir / label_path.name).unlink(missing_ok=True)

        print(f"[OK] {img_path} -> {label_path} ({split_name})")

    print("\n✔ Finished building plants_yolo_dataset")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("masks_json", help="masks.json from define_masks.py")
    ap.add_argument("images_root", help="folder where the images actually live")
    ap.add_argument("--out_root", default="plants_yolo_dataset")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    args = ap.parse_args()

    convert_masks_to_yolo(args.masks_json, args.images_root, args.out_root, args.train_ratio)
