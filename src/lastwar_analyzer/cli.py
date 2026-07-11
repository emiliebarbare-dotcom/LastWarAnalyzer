from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from .core import CombatResult, ReportAnalyzer, sha256_file
from .storage import append_result, load_processed_hashes

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_images(root: Path, config: dict, image: Path | None,
                   input_folder: Path | None) -> list[Path]:
    if image:
        return [image.resolve()]
    folder = (input_folder or root / config.get("input_folder", "input")).resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def print_result(result: CombatResult) -> None:
    print(f"\n[{result.image_path.name}]")
    print(f"{'Row':>3}  {'Hero':<18} {'Distance':>8} {'Damage':>12}  OCR / pass")
    print("-" * 88)
    for item in result.detections:
        damage = f"{item.damage_millions:.4f} M" if item.damage_millions is not None else "NOT READ"
        detail = f"{item.raw_ocr} / {item.ocr_variant} / {item.ocr_confidence:.3f}"
        print(f"{item.row:>3}  {item.hero:<18} {item.portrait_distance:>8} {damage:>12}  {detail}")
        for candidate in item.ocr_candidates[:3]:
            print(f"     candidate: {candidate.raw_text:<10} conf={candidate.confidence:.3f} "
                  f"score={candidate.score:.3f} pass={candidate.variant}")
    print("-" * 88)
    print(f"Total detected: {result.total_millions} M")


def print_summary(results: list[CombatResult], skipped: int, failed: int) -> None:
    totals: dict[str, float] = defaultdict(float)
    for result in results:
        for item in result.valid_detections:
            totals[item.hero] += item.damage_millions or 0
    print("\n" + "=" * 60)
    print("BATCH SUMMARY")
    print("=" * 60)
    print(f"Analyzed: {len(results)} | Skipped duplicates: {skipped} | Failed: {failed}")
    if totals:
        for hero, value in sorted(totals.items(), key=lambda x: x[1], reverse=True):
            print(f"{hero:<20} {value:>12.4f} M")
        print("-" * 36)
        print(f"{'TOTAL':<20} {sum(totals.values()):>12.4f} M")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Last War report analyzer")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "config.json")
    parser.add_argument("--image", type=Path, help="Analyze one image only")
    parser.add_argument("--input-folder", type=Path, help="Override the input folder")
    parser.add_argument("--keep-debug", action="store_true")
    parser.add_argument("--force", action="store_true", help="Analyze images already present in CSV")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config_path = args.config.resolve()
        root = config_path.parent
        config = load_config(config_path)
        output_csv = root / config["output_csv"]
        images = collect_images(root, config, args.image, args.input_folder)
        if not images:
            print("No image found in input folder.")
            return 2

        processed = set() if args.force else load_processed_hashes(output_csv)
        pending: list[tuple[Path, str]] = []
        skipped = 0
        for path in images:
            digest = sha256_file(path)
            if digest in processed:
                print(f"SKIP duplicate: {path.name}")
                skipped += 1
            else:
                pending.append((path, digest))

        if not pending:
            print("Nothing to analyze: all images are already in the CSV.")
            return 0

        print(f"Loading EasyOCR once for {len(pending)} image(s)...")
        analyzer = ReportAnalyzer(config, root)
        results: list[CombatResult] = []
        failed = 0
        for index, (path, _) in enumerate(pending, start=1):
            print(f"\n[{index}/{len(pending)}] Analyzing {path.name}...")
            try:
                debug = None
                if args.keep_debug:
                    debug = root / config["debug_folder"] / f"{path.stem}_{sha256_file(path)[:8]}"
                result = analyzer.analyze(path, debug)
                print_result(result)
                known_valid = [
                    item for item in result.valid_detections
                    if not item.hero.startswith("UNKNOWN_")
                ]
                if len(known_valid) >= 4:
                    append_result(output_csv, result)
                    results.append(result)
                else:
                    print(
                        "WARNING: report validation failed "
                        f"({len(known_valid)}/5 reliable rows); CSV not updated."
                    )
                    failed += 1
            except Exception as exc:
                failed += 1
                print(f"ERROR for {path.name}: {exc}", file=sys.stderr)

        print_summary(results, skipped, failed)
        print(f"CSV: {output_csv}")
        return 0 if failed == 0 else 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
