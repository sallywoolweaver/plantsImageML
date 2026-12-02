from PIL import Image


def orient_point(x, y, width, height, orientation):
    """Map pixel-center coordinates the same way as Pillow's EXIF transpose."""
    right = width - 1
    bottom = height - 1

    if orientation == 2:
        return right - x, y
    if orientation == 3:
        return right - x, bottom - y
    if orientation == 4:
        return x, bottom - y
    if orientation == 5:
        return y, x
    if orientation == 6:
        return bottom - y, x
    if orientation == 7:
        return bottom - y, right - x
    if orientation == 8:
        return y, right - x
    return x, y


def yolo_label_lines(image_path, entry):
    """Convert polygons to detection boxes in the image orientation YOLO reads."""
    with Image.open(image_path) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1)

    swapped_axes = orientation in (5, 6, 7, 8)
    output_width, output_height = (height, width) if swapped_axes else (width, height)
    lines = []
    for polygon in entry["polygons"]:
        plant_id = polygon.get("plant_id")
        if plant_id is None:
            continue

        points = polygon["points"]
        # A resumed image can contain legacy and newly drawn polygons.
        coordinate_space = polygon.get("coordinate_space", entry.get("coordinate_space"))
        if coordinate_space != "exif_transposed":
            points = [orient_point(x, y, width, height, orientation) for x, y in points]

        xs, ys = zip(*points)
        left, right = max(0, min(xs)), min(output_width, max(xs))
        top, bottom = max(0, min(ys)), min(output_height, max(ys))
        if right <= left or bottom <= top:
            continue

        center_x = (left + right) / (2 * output_width)
        center_y = (top + bottom) / (2 * output_height)
        box_width = (right - left) / output_width
        box_height = (bottom - top) / output_height
        class_id = int(plant_id) - 1
        lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return lines
