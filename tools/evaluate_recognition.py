"""Evaluate held-out, consented still images. No database writes or enrollment.

Manifest CSV: image,expected (relative image paths; use UNKNOWN for unregistered).
python tools/evaluate_recognition.py manifest.csv --output results.csv
Recognition is measured separately from liveness and temporal tracking.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2 as cv

import config
import database
from engines.face_engine import FaceEngine, face_quality
from engines.matching import Gallery


def evaluate(manifest, output, check_liveness=False):
    cfg = config.load_config()
    engine = FaceEngine(cfg)
    gallery = Gallery(database.get_all_embeddings())
    if not gallery.names:
        raise ValueError("Enroll at least one person before evaluating recognition")
    results = []
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"image", "expected"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must have image and expected columns")
        for record in reader:
            expected = record["expected"].strip()
            if not expected:
                raise ValueError("Every expected label must be nonempty")
            image_path = Path(record["image"])
            if not image_path.is_absolute():
                image_path = manifest.parent / image_path
            image = cv.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")
            faces = engine.detect(image)
            row = {
                "image": record["image"],
                "expected": expected,
                "predicted": "UNKNOWN",
                "status": "no_face",
                "cosine": -1.0,
                "runner_up": -1.0,
                "liveness_state": "not_tested",
                "live_score": "",
            }
            if faces is not None and len(faces) == 1:
                face = faces[0]
                good, reason, _ = face_quality(image, face, cfg)
                row["status"] = reason if not good else "unknown"
                if good:
                    match = gallery.match(
                        engine.embed(image, face),
                        cfg["match_threshold"],
                        cfg["match_margin"],
                    )
                    row.update(
                        predicted=match.name if match.status == "known" else "UNKNOWN",
                        status=match.status,
                        cosine=round(match.score, 4),
                        runner_up=round(match.runner_up, 4),
                    )
                    if check_liveness:
                        state, score = engine.liveness(image, face)
                        row.update(liveness_state=state, live_score=round(score, 4))
            elif faces is not None and len(faces) > 1:
                row["status"] = "multiple_faces"
            results.append(row)
    if not results:
        raise ValueError("Manifest has no examples")
    with open(output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    known = [r for r in results if r["expected"] != "UNKNOWN"]
    unknown = [r for r in results if r["expected"] == "UNKNOWN"]
    recognized = sum(
        r["predicted"] == r["expected"] and r["status"] == "known" for r in known
    )
    wrong = sum(
        r["status"] == "known" and r["predicted"] != r["expected"] for r in known
    )
    unknown_accepts = sum(r["status"] == "known" for r in unknown)
    unusable = sum(
        r["status"] not in ("known", "unknown", "uncertain") for r in results
    )
    print(
        f"{len(results)} held-out images; {unusable} no-face, multi-face or low-quality images"
    )
    print(
        f"Correct known identity: {recognized}/{len(known)} | Wrong known identity: {wrong}/{len(known)}"
    )
    print(f"Unregistered images falsely named: {unknown_accepts}/{len(unknown)}")
    print(f"Detailed scores saved: {output}")
    print(
        "These are image-level recognition results, not live system or liveness accuracy."
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("recognition-results.csv"))
    parser.add_argument("--liveness", action="store_true")
    args = parser.parse_args()
    try:
        evaluate(args.manifest, args.output, args.liveness)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
