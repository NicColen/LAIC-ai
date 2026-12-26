"""Run from the repository root with python -m bioclip."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from .encoder import fetch
from .features import FORMAT, digest, extract


def demo(directory):
    """Invent geometric crops with distinct views, not survey imagery."""
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for label in "ABCD":
        for i in range(9):
            if i == 6 and label in "CD":
                continue
            sample = f"{label}-{i}"
            # Non-square images exercise resize and center crop.
            image = Image.new("RGB", (270, 240), (22 + i * 4, 54, 90 if i < 6 else 135))
            draw = ImageDraw.Draw(image)
            bounds = (45 + i * 5, 35 + i, 185 + i * 5, 185 + i)
            if label == "A":
                draw.ellipse(bounds, fill="#ffb84d")
            elif label == "B":
                draw.rectangle(bounds, fill="#4ae1b2")
            elif label == "C":
                draw.polygon([(120 + i, 30), (60 + i, 185), (192, 185 + i)], fill="#f78998")
            else:
                draw.line(bounds, fill="#e4daff", width=26)
            path = directory / (sample + ".png")
            image.save(path)
            rows.append({
                "id": sample, "imageId": sample, "revision": "1", "label": label,
                "path": path.name, "sha256": digest(path.read_bytes()),
                "split": "query" if i >= 7 else "support",
                "group": f"survey-{i}" if i >= 7 else sample,
                "source": "external" if i < 6 else "local",
            })
    path = directory / "manifest.json"
    path.write_text(json.dumps({"format": FORMAT, "kind": "synthetic", "rows": rows}, indent=2))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo").add_argument("directory", type=Path)
    sub.add_parser("fetch").add_argument("checkpoint", type=Path)
    run = sub.add_parser("extract")
    run.add_argument("manifest", type=Path)
    for option in ("checkpoint", "cache", "out"):
        run.add_argument("--" + option, type=Path, required=True)
    run.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.command == "demo":
        print(demo(args.directory))
    elif args.command == "fetch":
        fetch(args.checkpoint)
        print("Checkpoint verified.")
    else:
        stats = extract(args.manifest, args.checkpoint, args.cache, args.out, args.batch_size)
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
