#!/usr/bin/env python3
"""Draw plant masks and save each polygon as it is completed.

Run these commands in a desktop terminal from the folder containing this script.
Replace raspberry_images with your photo folder or the path to one photo.
Use . if the photos are in the same folder as the script.

On the school server, activate the shared Python environment first.
    source ~/Desktop/plants/.venv/bin/activate

Start a new masks.json file
    python3 define_masks.py raspberry_images masks.json --plant_ids 1 2 3

Add to an existing masks.json or resume unfinished photos
    python3 define_masks.py raspberry_images masks.json --plant_ids 1 2 3 --append

Append mode skips plants already saved for each photo. Use a unique filename
for each photo so the editor can match it to its saved masks.

Left-click adds a vertex. Backspace undoes it. Esc clears the current polygon.
Enter saves the polygon after at least three vertices and advances to the next
plant. Press Q or close the window to stop. Completed polygons are saved.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image, ExifTags, ImageOps

# ----------------- helpers for date/time -----------------

def get_image_datetime(path):
    """
    Try to get DateTimeOriginal from EXIF.
    If missing, fall back to file modified time.
    Return ISO-8601 string (YYYY-MM-DDTHH:MM:SS).
    """
    try:
        img = Image.open(path)
        exif = img.getexif()
        if exif:
            # Find EXIF tag for DateTimeOriginal
            tag_map = {ExifTags.TAGS.get(k, k): k for k in exif.keys()}
            if "DateTimeOriginal" in tag_map:
                dt_raw = exif.get(tag_map["DateTimeOriginal"])
                # EXIF format: "YYYY:MM:DD HH:MM:SS"
                if isinstance(dt_raw, str):
                    dt_raw = dt_raw.strip()
                    dt = datetime.strptime(dt_raw, "%Y:%m:%d %H:%M:%S")
                    return dt.isoformat()
    except Exception:
        pass  # fall back

    # Fall back to file modification time
    try:
        ts = os.path.getmtime(path)
        dt = datetime.fromtimestamp(ts)
        return dt.isoformat()
    except Exception:
        return None

# ----------------- helpers for JSON storage -----------------

def load_existing_masks(masks_json_path):
    """
    Load existing masks.json if it exists.
    Supports:
      - new format: {"images": [ ... ]}
      - old format: {"reference_image": ..., "polygons": [...]}
    Returns dictionary in unified form: {"images": [ ... ]}.
    """
    with open(masks_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # New format already
    if isinstance(data, dict) and "images" in data and isinstance(data["images"], list):
        return data

    # Old single-image format → convert
    if isinstance(data, dict) and "reference_image" in data and "polygons" in data:
        return {"images": [data]}

    raise ValueError("Expected a mask file with image entries and polygons.")


def save_masks(path, data):
    """Replace the JSON only after the complete new version has been written."""
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as draft:
        draft_path = Path(draft.name)
        try:
            json.dump(data, draft, indent=2)
            draft.write("\n")
            draft.flush()
            draft.close()
            draft_path.replace(path)
        finally:
            draft_path.unlink(missing_ok=True)

# ----------------- interactive polygon drawing -----------------

def draw_polygon_for_plant(ax, plant_id, fig):
    pts = []
    line, = ax.plot([], [], marker='o', linewidth=1, color='yellow')
    poly_patch = None
    ax.set_title(f"Draw polygon for plant_id={plant_id}. "
                 f"Enter=save, Backspace=undo, Esc=reset, Q=quit")

    def redraw():
        nonlocal poly_patch
        xs, ys = zip(*pts) if pts else ([], [])
        line.set_data(xs, ys)
        if poly_patch:
            poly_patch.remove()
            poly_patch = None
        if len(pts) >= 3:
            poly_patch = Polygon(pts, closed=True, fill=False, edgecolor='y', linewidth=2)
            ax.add_patch(poly_patch)
        fig.canvas.draw_idle()

    def onclick(event):
        if event.inaxes != ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        pts.append((event.xdata, event.ydata))
        redraw()

    finished = {"done": False, "cancel": False}

    def onkey(event):
        if event.key == 'enter':
            if len(pts) >= 3:
                finished["done"] = True
        elif event.key == 'backspace':
            if pts:
                pts.pop()
                redraw()
        elif event.key == 'escape':
            pts.clear()
            redraw()
        elif event.key in ('q', 'Q'):
            finished["cancel"] = True

    cid1 = fig.canvas.mpl_connect('button_press_event', onclick)
    cid2 = fig.canvas.mpl_connect('key_press_event', onkey)

    while plt.fignum_exists(fig.number) and not (finished["done"] or finished["cancel"]):
        plt.pause(0.05)

    fig.canvas.mpl_disconnect(cid1)
    fig.canvas.mpl_disconnect(cid2)

    return pts if finished["done"] else None

# ----------------- main logic -----------------

def list_images_in_folder(folder):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = []
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(exts):
            files.append(os.path.join(folder, name))
    return files


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("reference_path", help="Path to a single image OR a folder of images")
    ap.add_argument("masks_json", type=Path, help="Output masks JSON file")
    ap.add_argument("--plant_ids", nargs='+', required=True, help="List of plant IDs, e.g. 1 2 3")
    ap.add_argument("--append", action="store_true", help="Continue an existing masks JSON file")
    args = ap.parse_args()

    if args.append:
        try:
            masks_data = load_existing_masks(args.masks_json)
        except (OSError, ValueError) as error:
            ap.error(f"Cannot continue {args.masks_json}: {error}")
    else:
        if args.masks_json.exists():
            ap.error(f"{args.masks_json} already exists. Use --append to continue it or choose a new file.")
        masks_data = {"images": []}

    if os.path.isdir(args.reference_path):
        image_paths = list_images_in_folder(args.reference_path)
        if not image_paths:
            ap.error(f"No images found in folder: {args.reference_path}")
    else:
        image_paths = [args.reference_path]

    # Match by filename so masks copied from another machine can be resumed.
    entries_by_filename = {
        Path(entry["reference_image"]).name: entry for entry in masks_data["images"]
    }

    matplotlib.use("TkAgg")
    fig, ax = plt.subplots()
    plt.tight_layout()

    for img_idx, img_path in enumerate(image_paths, start=1):
        print(f"\n=== Image {img_idx}/{len(image_paths)}: {img_path} ===")

        filename = Path(img_path).name
        entry = entries_by_filename.get(filename)
        saved_ids = {str(poly["plant_id"]) for poly in entry["polygons"]} if entry else set()
        plant_ids = [pid for pid in dict.fromkeys(args.plant_ids) if pid not in saved_ids]
        if not plant_ids:
            print("All requested plants are already saved.")
            continue

        with Image.open(img_path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
        ax.clear()
        ax.imshow(img)
        ax.set_axis_off()
        fig.canvas.draw_idle()

        for pid in plant_ids:
            points = draw_polygon_for_plant(ax, pid, fig)
            if points is None:
                print("Annotation stopped. Completed polygons are already saved.")
                plt.close(fig)
                return

            if entry is None:
                entry = {
                    "reference_image": img_path,
                    "date": get_image_datetime(img_path),
                    "polygons": [],
                }
                masks_data["images"].append(entry)
            entry["polygons"].append({
                "plant_id": pid,
                "points": points,
                "coordinate_space": "exif_transposed",
            })
            save_masks(args.masks_json, masks_data)
            print(f"Saved Plant {pid} for {filename} to {args.masks_json}", flush=True)

    plt.close(fig)
    print("\nAnnotation complete.")


if __name__ == "__main__":
    main()
