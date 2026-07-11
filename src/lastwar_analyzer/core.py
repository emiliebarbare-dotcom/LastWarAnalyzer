from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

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


@dataclass
class CombatResult:
    image_path: Path
    image_hash: str
    detections: list[Detection]

    @property
    def valid_detections(self) -> list[Detection]:
        return [d for d in self.detections if d.damage_millions is not None]

    @property
    def total_millions(self) -> float:
        return round(sum(d.damage_millions or 0 for d in self.valid_detections), 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scaled_rect(image_width: int, image_height: int, reference_width: int,
                reference_height: int, x: float, y: float, width: float,
                height: float) -> tuple[int, int, int, int]:
    scale_x = image_width / reference_width
    scale_y = image_height / reference_height
    return (
        round(x * scale_x),
        round(y * scale_y),
        round((x + width) * scale_x),
        round((y + height) * scale_y),
    )


def safe_crop(image: Image.Image, rect: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = rect
    left, top = max(0, left), max(0, top)
    right, bottom = min(image.width, right), min(image.height, bottom)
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


def identify_hero(portrait: Image.Image,
                  template_hashes: dict[str, imagehash.ImageHash],
                  threshold: int) -> tuple[str, int]:
    portrait_hash = imagehash.phash(portrait.convert("RGB"))
    ranked = sorted(
        ((hero, portrait_hash - template_hash)
         for hero, template_hash in template_hashes.items()),
        key=lambda item: item[1],
    )
    hero, distance = ranked[0]
    return (f"UNKNOWN_{hero}" if distance > threshold else hero, distance)


def build_damage_variants(image: Image.Image) -> dict[str, np.ndarray]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    variants: dict[str, np.ndarray] = {}
    for scale in (4, 6, 8):
        variants[f"gray_x{scale}"] = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    base = variants["gray_x6"]
    denoised = cv2.bilateralFilter(base, 5, 35, 35)
    variants["bilateral_x6"] = denoised
    variants["clahe_x6"] = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(base)
    _, otsu = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    variants["otsu_x6"] = otsu
    variants["otsu_inv_x6"] = cv2.bitwise_not(otsu)
    variants["adaptive_x6"] = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 5
    )
    return variants


def normalize_ocr_text(raw_text: str) -> str:
    value = raw_text.upper().replace(" ", "").replace(",", ".")
    for source, target in {"O": "0", "I": "1", "L": "1", "|": "1"}.items():
        value = value.replace(source, target)
    return value


def parse_damage(raw_text: str) -> float | None:
    value = normalize_ocr_text(raw_text)
    match = re.search(r"(\d+(?:\.\d+)?)\s*([MK])", value)
    if not match:
        return None
    number_text, unit = match.groups()
    if "." not in number_text and len(number_text) >= 2:
        number_text = f"{number_text[:-1]}.{number_text[-1]}"
    number = float(number_text)
    if unit == "K":
        number /= 1000.0
    return round(number, 4)


def score_candidate(raw_text: str, confidence: float,
                    damage: float | None) -> float:
    if damage is None:
        return -1.0
    normalized = normalize_ocr_text(raw_text)
    score = float(confidence)
    if re.search(r"\d+\.\d[MK]", normalized):
        score += 0.40
    elif "." in normalized:
        score += 0.15
    if normalized.endswith(("M", "K")):
        score += 0.10
    if re.fullmatch(r"\d+(?:\.\d+)?[MK]", normalized):
        score += 0.10
    return score


def read_damage(reader: easyocr.Reader, damage_image: Image.Image,
                allowlist: str) -> tuple[str, float | None, float, str,
                                         list[OcrCandidate], dict[str, np.ndarray]]:
    variants = build_damage_variants(damage_image)
    candidates: list[OcrCandidate] = []
    for variant_name, array in variants.items():
        results = reader.readtext(
            array, detail=1, paragraph=False, allowlist=allowlist,
            decoder="beamsearch", beamWidth=5
        )
        parsed: list[tuple[str, float]] = []
        for item in results:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                text = str(item[1]).strip()
                if text:
                    try:
                        confidence = float(item[2])
                    except (TypeError, ValueError):
                        confidence = 0.0
                    parsed.append((text, confidence))
        if not parsed:
            continue
        raw_text = "".join(text for text, _ in parsed)
        confidence = sum(conf for _, conf in parsed) / len(parsed)
        damage = parse_damage(raw_text)
        candidates.append(OcrCandidate(
            variant_name, raw_text, confidence, damage,
            score_candidate(raw_text, confidence, damage)
        ))

    valid = [c for c in candidates if c.damage_millions is not None]
    if not valid:
        raw = candidates[0].raw_text if candidates else ""
        return raw, None, 0.0, "", candidates, variants

    max_digits = max(len(re.sub(r"\D", "", normalize_ocr_text(c.raw_text)))
                     for c in valid)
    adjusted: list[OcrCandidate] = []
    for c in valid:
        digit_length = len(re.sub(r"\D", "", normalize_ocr_text(c.raw_text)))
        bonus = 0.65 if max_digits >= 3 and digit_length == max_digits else 0.0
        if max_digits >= 3 and digit_length < max_digits:
            bonus = -0.15
        adjusted.append(OcrCandidate(
            c.variant, c.raw_text, c.confidence, c.damage_millions,
            c.score + bonus
        ))

    best_by_reading: dict[tuple[str, float], OcrCandidate] = {}
    for c in adjusted:
        key = (normalize_ocr_text(c.raw_text), c.damage_millions or 0.0)
        if key not in best_by_reading or c.score > best_by_reading[key].score:
            best_by_reading[key] = c
    ranked = sorted(best_by_reading.values(), key=lambda c: c.score, reverse=True)
    best = ranked[0]
    return (best.raw_text, best.damage_millions, best.confidence,
            best.variant, ranked, variants)


def detect_attacker_portrait_frames(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Locate the five orange attacker portrait frames.

    The report can be cropped or padded differently between screenshots, so
    coordinates based on the full image size are unreliable. The orange hero
    frames are stable anchors inside the combat-statistics panel.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 100, 120], dtype=np.uint8),
        np.array([30, 255, 255], dtype=np.uint8),
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[index])
        if (
            x < image.width * 0.5
            and 60 <= width <= 85
            and 60 <= height <= 85
            and area >= 900
        ):
            candidates.append((x, y, width, height, area))

    # Find a vertical group of five frames with near-identical x coordinates
    # and the regular 93 px spacing used by the report UI.
    candidates.sort(key=lambda item: (item[0], item[1]))
    best_group: list[tuple[int, int, int, int, int]] = []
    for anchor in candidates:
        group = [c for c in candidates if abs(c[0] - anchor[0]) <= 5]
        group.sort(key=lambda item: item[1])
        for start in range(max(1, len(group) - 4)):
            subset = group[start:start + 5]
            if len(subset) != 5:
                continue
            spacings = [subset[i + 1][1] - subset[i][1] for i in range(4)]
            if all(86 <= spacing <= 100 for spacing in spacings):
                best_group = subset
                break
        if best_group:
            break

    if len(best_group) != 5:
        return []
    return [(x, y, width, height) for x, y, width, height, _ in best_group]


class ReportAnalyzer:
    def __init__(self, config: dict, root: Path):
        self.config = config
        self.root = root
        self.template_hashes = load_template_hashes(root / config["template_folder"])
        self.reader = easyocr.Reader(
            config["ocr"]["languages"],
            gpu=bool(config["ocr"].get("gpu", False)),
        )

    def analyze(self, image_path: Path, debug_folder: Path | None = None) -> CombatResult:
        image_hash = sha256_file(image_path)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        cfg = self.config
        ref_w, ref_h = cfg["reference_size"]["width"], cfg["reference_size"]["height"]
        portrait, damage = cfg["portrait"], cfg["damage"]
        detections: list[Detection] = []

        if debug_folder:
            debug_folder.mkdir(parents=True, exist_ok=True)

        frames = detect_attacker_portrait_frames(image)
        use_auto_layout = len(frames) == 5

        for index in range(1, 6):
            if use_auto_layout:
                frame_x, frame_y, frame_w, frame_h = frames[index - 1]
                # The reference portrait templates are the inner 58x54 area of
                # the stable 73x72 orange frame.
                portrait_rect = (
                    frame_x + 10, frame_y + 9,
                    frame_x + 68, frame_y + 63,
                )
                center_y = frame_y + frame_h / 2
                # Damage text sits at a fixed offset from the right edge of the
                # attacker portrait frame. This remains valid when the whole
                # screenshot is cropped or padded.
                damage_left = frame_x + frame_w + 78
                damage_rect = (
                    damage_left, round(center_y - damage["height"] / 2),
                    damage_left + 180, round(center_y + damage["height"] / 2),
                )
            else:
                center_y = cfg["rows"][index - 1]
                portrait_rect = scaled_rect(
                    image.width, image.height, ref_w, ref_h, portrait["x"],
                    center_y - portrait["height"] / 2,
                    portrait["width"], portrait["height"]
                )
                damage_rect = scaled_rect(
                    image.width, image.height, ref_w, ref_h, damage["x"],
                    center_y - damage["height"] / 2,
                    damage["width"], damage["height"]
                )
            portrait_image = safe_crop(image, portrait_rect)
            damage_image = safe_crop(image, damage_rect)
            hero, distance = identify_hero(
                portrait_image, self.template_hashes,
                int(cfg["portrait_hash_threshold"])
            )
            raw, value, confidence, variant, candidates, variants = read_damage(
                self.reader, damage_image, cfg["ocr"]["allowlist"]
            )
            detections.append(Detection(
                index, hero, distance, value, raw, confidence, variant, candidates
            ))

            if debug_folder:
                portrait_image.save(debug_folder / f"row_{index}_portrait.png")
                damage_image.save(debug_folder / f"row_{index}_damage_original.png")
                for name, array in variants.items():
                    cv2.imwrite(str(debug_folder / f"row_{index}_damage_{name}.png"), array)
                if variant in variants:
                    cv2.imwrite(str(debug_folder / f"row_{index}_damage_best.png"), variants[variant])

        return CombatResult(image_path, image_hash, detections)
