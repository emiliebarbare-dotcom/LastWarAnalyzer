from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import easyocr
import imagehash
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OcrCandidate:
    variant: str
    raw_text: str
    confidence: float
    damage_millions: float | None
    score: float


@dataclass
class Detection:
    row: int
    hero: str
    portrait_distance: int
    damage_millions: float | None
    raw_ocr: str
    ocr_confidence: float = 0.0
    ocr_variant: str = ""
    ocr_candidates: list[OcrCandidate] = field(default_factory=list)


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


def pil_to_rgb(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def build_damage_variants(image: Image.Image) -> dict[str, np.ndarray]:
    """Build several OCR inputs without writing temporary files to disk."""
    rgb = pil_to_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    variants: dict[str, np.ndarray] = {}

    for scale in (4, 6, 8):
        enlarged = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        variants[f"gray_x{scale}"] = enlarged

    base = variants["gray_x6"]
    denoised = cv2.bilateralFilter(base, 5, 35, 35)
    variants["bilateral_x6"] = denoised

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(base)
    variants["clahe_x6"] = clahe

    _, otsu = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    variants["otsu_x6"] = otsu
    variants["otsu_inv_x6"] = cv2.bitwise_not(otsu)

    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    variants["adaptive_x6"] = adaptive

    return variants


def normalize_ocr_text(raw_text: str) -> str:
    value = raw_text.upper().replace(" ", "").replace(",", ".")
    replacements = {
        "O": "0",
        "I": "1",
        "L": "1",
        "|": "1",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


def parse_damage(raw_text: str) -> float | None:
    value = normalize_ocr_text(raw_text)
    match = re.search(r"(\d+(?:\.\d+)?)\s*([MK])", value)
    if not match:
        return None

    number_text = match.group(1)
    unit = match.group(2)

    # This Last War report field is displayed with exactly one decimal digit.
    # EasyOCR often removes the tiny decimal point: 197M -> 19.7M.
    if "." not in number_text and len(number_text) >= 2:
        number_text = f"{number_text[:-1]}.{number_text[-1]}"

    number = float(number_text)
    if unit == "K":
        number /= 1000.0

    return round(number, 4)


def score_candidate(raw_text: str, confidence: float, damage: float | None) -> float:
    if damage is None:
        return -1.0

    normalized = normalize_ocr_text(raw_text)
    score = float(confidence)

    # Last War normally displays one decimal digit in this report field.
    if re.search(r"\d+\.\d[MK]", normalized):
        score += 0.40
    elif "." in normalized:
        score += 0.15

    if normalized.endswith(("M", "K")):
        score += 0.10

    if re.fullmatch(r"\d+(?:\.\d+)?[MK]", normalized):
        score += 0.10

    return score


def extract_easyocr_result(result: object) -> tuple[str, float] | None:
    if not isinstance(result, (list, tuple)) or len(result) < 3:
        return None
    text = str(result[1]).strip()
    try:
        confidence = float(result[2])
    except (TypeError, ValueError):
        confidence = 0.0
    if not text:
        return None
    return text, confidence


def read_damage(
    reader: easyocr.Reader,
    damage_image: Image.Image,
    allowlist: str,
) -> tuple[str, float | None, float, str, list[OcrCandidate], dict[str, np.ndarray]]:
    variants = build_damage_variants(damage_image)
    candidates: list[OcrCandidate] = []

    for variant_name, array in variants.items():
        results = reader.readtext(
            array,
            detail=1,
            paragraph=False,
            allowlist=allowlist,
            decoder="beamsearch",
            beamWidth=5,
        )

        parsed_results = [
            parsed
            for item in results
            if (parsed := extract_easyocr_result(item)) is not None
        ]
        if not parsed_results:
            continue

        raw_text = "".join(text for text, _ in parsed_results)
        confidence = sum(conf for _, conf in parsed_results) / len(parsed_results)
        damage = parse_damage(raw_text)
        score = score_candidate(raw_text, confidence, damage)

        candidates.append(
            OcrCandidate(
                variant=variant_name,
                raw_text=raw_text,
                confidence=confidence,
                damage_millions=damage,
                score=score,
            )
        )

    valid = [candidate for candidate in candidates if candidate.damage_millions is not None]
    if not valid:
        raw = candidates[0].raw_text if candidates else ""
        return raw, None, 0.0, "", candidates, variants

    # A frequent OCR failure is dropping one or more leading digits. When at least
    # one plausible longer reading exists, favour it over a shorter truncated one.
    digit_lengths = [
        len(re.sub(r"\D", "", normalize_ocr_text(candidate.raw_text)))
        for candidate in valid
    ]
    max_digit_length = max(digit_lengths, default=0)

    adjusted: list[OcrCandidate] = []
    for candidate in valid:
        digit_length = len(re.sub(r"\D", "", normalize_ocr_text(candidate.raw_text)))
        length_bonus = 0.0
        if max_digit_length >= 3:
            if digit_length == max_digit_length:
                length_bonus = 0.65
            elif digit_length < max_digit_length:
                length_bonus = -0.15

        adjusted.append(
            OcrCandidate(
                variant=candidate.variant,
                raw_text=candidate.raw_text,
                confidence=candidate.confidence,
                damage_millions=candidate.damage_millions,
                score=candidate.score + length_bonus,
            )
        )

    # Deduplicate equivalent readings and retain the strongest occurrence.
    best_by_reading: dict[tuple[str, float], OcrCandidate] = {}
    for candidate in adjusted:
        key = (normalize_ocr_text(candidate.raw_text), candidate.damage_millions or 0.0)
        previous = best_by_reading.get(key)
        if previous is None or candidate.score > previous.score:
            best_by_reading[key] = candidate

    best = max(best_by_reading.values(), key=lambda item: item.score)
    ranked = sorted(best_by_reading.values(), key=lambda item: item.score, reverse=True)

    return (
        best.raw_text,
        best.damage_millions,
        best.confidence,
        best.variant,
        ranked,
        variants,
    )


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


def save_debug_variants(
    debug_folder: Path,
    row: int,
    variants: dict[str, np.ndarray],
    selected_variant: str,
) -> None:
    for variant_name, array in variants.items():
        path = debug_folder / f"row_{row}_damage_{variant_name}.png"
        cv2.imwrite(str(path), array)

    selected = variants.get(selected_variant)
    if selected is not None:
        cv2.imwrite(str(debug_folder / f"row_{row}_damage_best.png"), selected)


def run(config_path: Path, image_override: Path | None, keep_debug: bool) -> int:
    root = config_path.resolve().parent
    config = load_config(config_path)

    image_path = image_override or root / config["input_image"]
    template_folder = root / config["template_folder"]
    debug_folder = root / config["debug_folder"]
    output_csv = root / config["output_csv"]

    if keep_debug:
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

        (
            raw_ocr,
            damage_millions,
            ocr_confidence,
            ocr_variant,
            ocr_candidates,
            variants,
        ) = read_damage(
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
                ocr_confidence=ocr_confidence,
                ocr_variant=ocr_variant,
                ocr_candidates=ocr_candidates,
            )
        )

        if keep_debug:
            portrait_image.save(debug_folder / f"row_{index}_portrait.png")
            damage_image.save(debug_folder / f"row_{index}_damage_original.png")
            save_debug_variants(debug_folder, index, variants, ocr_variant)

    print()
    print(f"{'Row':>3}  {'Hero':<18} {'Distance':>8} {'Damage':>12}  OCR / pass")
    print("-" * 88)

    for item in detections:
        damage_text = (
            f"{item.damage_millions:.4f} M"
            if item.damage_millions is not None
            else "NOT READ"
        )
        detail = f"{item.raw_ocr} / {item.ocr_variant} / {item.ocr_confidence:.3f}"
        print(
            f"{item.row:>3}  {item.hero:<18} "
            f"{item.portrait_distance:>8} {damage_text:>12}  {detail}"
        )
        for candidate in item.ocr_candidates[:3]:
            print(
                f"     candidate: {candidate.raw_text:<10} "
                f"conf={candidate.confidence:.3f} score={candidate.score:.3f} "
                f"pass={candidate.variant}"
            )

    valid = [item for item in detections if item.damage_millions is not None]
    if valid:
        total = round(sum(item.damage_millions or 0 for item in valid), 4)
        print("-" * 88)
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
        help="Save row crops and every OCR preprocessing pass",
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
