from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .core import CombatResult

FIELDS = [
    "Timestamp", "CombatId", "ImageFile", "ImageHash", "Row", "Hero",
    "DamageMillions", "TotalMillions", "PortraitDistance", "RawOcr"
]


def migrate_csv(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        rows = list(reader)
        current_fields = reader.fieldnames or []
    if current_fields == FIELDS:
        return
    normalized = [{field: row.get(field, "") for field in FIELDS} for row in rows]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(normalized)


def load_processed_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    migrate_csv(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return {
            row.get("ImageHash", "").strip()
            for row in csv.DictReader(handle, delimiter=";")
            if row.get("ImageHash", "").strip()
        }


def append_result(path: Path, result: CombatResult) -> None:
    valid = result.valid_detections
    if not valid:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    migrate_csv(path)
    exists = path.exists() and path.stat().st_size > 0
    timestamp = datetime.now()
    combat_id = f"{timestamp:%Y%m%d-%H%M%S}-{result.image_hash[:8]}"
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter=";")
        if not exists:
            writer.writeheader()
        for item in valid:
            writer.writerow({
                "Timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "CombatId": combat_id,
                "ImageFile": result.image_path.name,
                "ImageHash": result.image_hash,
                "Row": item.row,
                "Hero": item.hero,
                "DamageMillions": item.damage_millions,
                "TotalMillions": result.total_millions,
                "PortraitDistance": item.portrait_distance,
                "RawOcr": item.raw_ocr,
            })
