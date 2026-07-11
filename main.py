from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import easyocr
import imagehash
from PIL import Image


@dataclass
class Detection:
    row: int
    hero: str
    portrait_distance: int
    damage_millions: float | None
    raw_ocr: str


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def scaled_rect(
    image_width: int,
    image_height: int,
    reference_width: int,
    reference_height: int,
    x: float,
    y: float,
    width: float,
    height: float,
) -> tuple[int, int, int, int]:
    scale_x = image_width / reference_width
    scale_y = image_height / reference_height

    left = round(x * scale_x)
    top = round(y * scale_y)
    right = round((x + width) * scale_x)
    bottom = round((y + height) * scale_y)

    return left, top, right, bottom


def safe_crop(image: Image.Image, rect: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = rect
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)

    if right <= left or bottom <= top:
        raise ValueError(f"Invalid crop rectangle: {rect}")

    return image.crop((left, top, right, bottom))


def load_template_hashes(template_folder: Path) -> dict[str, imagehash.ImageHash]:
    templates: dict[str, imagehash.ImageHash] = {}

    for path in sorted(template_folder.glob("*.png")):
        with Image.open(path) as image:
            templates[path.stem] = imagehash.phash(image.convert("RGB"))

    if not templates:
        raise RuntimeError(f"No portrait templates found in: {template_folder}")

    return templates


def identify_hero(
    portrait: Image.Image,
    template_hashes: dict[str, imagehash.ImageHash],
    threshold: int,
) -> tuple[str, int]:
    portrait_hash = imagehash.phash(portrait.convert("RGB"))

    ranked = sorted(
        ((hero, portrait_hash - template_hash) for hero, template_hash in template_hashes.items()),
        key=lambda item: item[1],
    )

    hero, distance = ranked[0]
    if distance > threshold:
        return f"UNKNOWN_{hero}", distance

    return hero, distance


def preprocess_damage(image: Image.Image) -> Image.Image:
    array = cv2.cvtColor(
        cv2.imread(str(save_temp_image(image))),
        cv2.COLOR_BGR2GRAY,
    )

    array = cv2.resize(array, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    array = cv2.GaussianBlur(array, (3, 3), 0)

    # White text on dark/colored game background.
    _, binary = cv2.threshold(array, 155, 255, cv2.THRESH_BINARY)

    return Image.fromarray(binary)


_TEMP_PATH = Path(__file__).resolve().parent / "debug" / "_temp_crop.png"


def save_temp_image(image: Image.Image) -> Path:
    _TEMP_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.save(_TEMP_PATH)
    return _TEMP_PATH


def parse_damage(raw_text: str) -> float | None:
    value = raw_text.upper().replace(" ", "").replace(",", ".")

    replacements = {
        "O": "0",
        "I": "1",
        "L": "1",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)

    match = re.search(r"(\d+(?:\.\d+)?)\s*([MK])", value)
    if not match:
        return None

    number = float(match.group(1))
    unit = match.group(2)

    if unit == "K":
        number /= 1000.0

    return round(number, 4)


def read_damage(
    reader: easyocr.Reader,
    damage_image: Image.Image,
    allowlist: str,
) -> tuple[str, float | None]:
    processed = preprocess_damage(damage_image)
    array = cv2.cvtColor(
        cv2.imread(str(save_temp_image(processed))),
        cv2.COLOR_BGR2RGB,
    )

    results = reader.readtext(
        array,
        detail=0,
        paragraph=False,
        allowlist=allowlist,
    )

    raw_text = " ".join(str(item) for item in results).strip()
    return raw_text, parse_damage(raw_text)


def append_csv(path: Path, detections: Iterable[Detection]) -> None:
    detections = list(detections)
    valid = [item for item in detections if item.damage_millions is not None]

    if not valid:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    timestamp = datetime.now()
    combat_id = timestamp.strftime("%Y%m%d-%H%M%S")
    total = round(sum(item.damage_millions or 0 for item in valid), 4)

    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Timestamp",
                "CombatId",
                "Row",
                "Hero",
                "DamageMillions",
                "TotalMillions",
                "PortraitDistance",
                "RawOcr",
            ],
            delimiter=";",
        )

        if not exists:
            writer.writeheader()

        for item in valid:
            writer.writerow(
                {
                    "Timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "CombatId": combat_id,
                    "Row": item.row,
                    "Hero": item.hero,
                    "DamageMillions": item.damage_millions,
                    "TotalMillions": total,
                    "PortraitDistance": item.portrait_distance,
                    "RawOcr": item.raw_ocr,
                }
            )


def run(config_path: Path, image_override: Path | None, keep_debug: bool) -> int:
    root = config_path.resolve().parent
    config = load_config(config_path)

    image_path = image_override or root / config["input_image"]
    template_folder = root / config["template_folder"]
    debug_folder = root / config["debug_folder"]
    output_csv = root / config["output_csv"]

    debug_folder.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    reference_width = config["reference_size"]["width"]
    reference_height = config["reference_size"]["height"]
    portrait = config["portrait"]
    damage = config["damage"]

    template_hashes = load_template_hashes(template_folder)

    print("Loading EasyOCR...")
    reader = easyocr.Reader(
        config["ocr"]["languages"],
        gpu=bool(config["ocr"].get("gpu", False)),
    )

    detections: list[Detection] = []

    for index, center_y in enumerate(config["rows"], start=1):
        portrait_rect = scaled_rect(
            image.width,
            image.height,
            reference_width,
            reference_height,
            portrait["x"],
            center_y - portrait["height"] / 2,
            portrait["width"],
            portrait["height"],
        )

        damage_rect = scaled_rect(
            image.width,
            image.height,
            reference_width,
            reference_height,
            damage["x"],
            center_y - damage["height"] / 2,
            damage["width"],
            damage["height"],
        )

        portrait_image = safe_crop(image, portrait_rect)
        damage_image = safe_crop(image, damage_rect)

        hero, distance = identify_hero(
            portrait_image,
            template_hashes,
            int(config["portrait_hash_threshold"]),
        )

        raw_ocr, damage_millions = read_damage(
            reader,
            damage_image,
            config["ocr"]["allowlist"],
        )

        detections.append(
            Detection(
                row=index,
                hero=hero,
                portrait_distance=distance,
                damage_millions=damage_millions,
                raw_ocr=raw_ocr,
            )
        )

        if keep_debug:
            portrait_image.save(debug_folder / f"row_{index}_portrait.png")
            damage_image.save(debug_folder / f"row_{index}_damage.png")
            preprocess_damage(damage_image).save(
                debug_folder / f"row_{index}_damage_processed.png"
            )

    print()
    print(f"{'Row':>3}  {'Hero':<18} {'Distance':>8} {'Damage':>12}  OCR")
    print("-" * 68)

    for item in detections:
        damage_text = (
            f"{item.damage_millions:.4f} M"
            if item.damage_millions is not None
            else "NOT READ"
        )
        print(
            f"{item.row:>3}  {item.hero:<18} "
            f"{item.portrait_distance:>8} {damage_text:>12}  {item.raw_ocr}"
        )

    valid = [item for item in detections if item.damage_millions is not None]
    if valid:
        total = round(sum(item.damage_millions or 0 for item in valid), 4)
        print("-" * 68)
        print(f"Total detected: {total} M")
        append_csv(output_csv, detections)
        print(f"CSV updated: {output_csv}")
        return 0

    print("No valid damage value detected.")
    return 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Last War report analyzer - image prototype"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.json",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Override the input image defined in config.json",
    )
    parser.add_argument(
        "--keep-debug",
        action="store_true",
        help="Save row crops and processed OCR images",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        return run(args.config, args.image, args.keep_debug)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
