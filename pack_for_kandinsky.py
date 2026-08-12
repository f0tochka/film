#!/usr/bin/env python3
"""
Pack processed images and prompts into a folder ready to be transferred to a machine
running Kandinsky 5.0 Video Lite.

Usage:
  python pack_for_kandinsky.py --config config.yaml --output export_for_kandinsky

Behavior:
 - Reads processed images from processed_dir (from config or ./processed)
 - Reads prompt_state_file (from config or ./prompt_state.json) and pairs prompts in order
   with sorted processed images. If prompts are missing, generates a fallback prompt per image.
 - For each image writes:
     export_for_kandinsky/images/<img_filename>
     export_for_kandinsky/prompts/<img_basename>.json  (contains prompt, fps, duration, seed, width, height)
 - Writes a manifest.json listing packed items.

Notes:
 - This script assumes the processing pipeline produced images named like <original>_processed.jpg
   and that prompts were appended to prompt_state.json in the same order as images were processed.
 - If the prompt list length differs from images, a warning is logged and pairing truncates to min(len(images), len(prompts)).
"""

import argparse
import json
import logging
from pathlib import Path
import shutil
import yaml
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


def load_config(path: Path):
    if path and path.exists():
        try:
            return yaml.safe_load(path.read_text()) or {}
        except Exception as e:
            logging.warning("Failed to read config %s: %s", path, e)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml", help="Path to config yaml (optional)")
    p.add_argument("--processed", default=None, help="Path to processed images dir (overrides config)")
    p.add_argument("--prompt_state", default=None, help="Path to prompt_state.json (overrides config)")
    p.add_argument("--output", default="export_for_kandinsky", help="Output export folder")
    p.add_argument("--fps", type=int, default=None, help="Optional override fps for exported prompts")
    p.add_argument("--duration", type=float, default=None, help="Optional override duration for exported prompts")
    args = p.parse_args()

    cfg = load_config(Path(args.config))

    processed_dir = Path(args.processed) if args.processed else Path(cfg.get("processed_dir", "processed"))
    prompt_state_file = Path(args.prompt_state) if args.prompt_state else Path(cfg.get("prompt_state_file", "prompt_state.json"))
    out = Path(args.output)

    fps = args.fps if args.fps is not None else cfg.get("fps", 30)
    duration = args.duration if args.duration is not None else cfg.get("duration", 3.0)
    seed = cfg.get("kandinsky_seed")

    if not processed_dir.exists():
        logging.error("Processed directory does not exist: %s", processed_dir)
        return

    images = sorted([p for p in processed_dir.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    if not images:
        logging.error("No processed images found in %s", processed_dir)
        return

    prompts = []
    if prompt_state_file.exists():
        try:
            j = json.loads(prompt_state_file.read_text())
            if isinstance(j, dict) and "prompts" in j and isinstance(j["prompts"], list):
                prompts = j["prompts"]
            elif isinstance(j, list):
                prompts = j
            else:
                logging.warning("prompt_state.json has unexpected format; falling back to no prompts")
        except Exception as e:
            logging.warning("Failed to read prompt_state.json: %s", e)
    else:
        logging.info("No prompt_state.json found at %s — will generate fallback prompts", prompt_state_file)

    n_images = len(images)
    n_prompts = len(prompts)
    if n_prompts and n_prompts != n_images:
        logging.warning("Number of prompts (%d) differs from number of processed images (%d). Pairing by order up to min length.", n_prompts, n_images)

    pair_count = min(n_images, n_prompts) if n_prompts else n_images

    images_out = out / "images"
    prompts_out = out / "prompts"
    images_out.mkdir(parents=True, exist_ok=True)
    prompts_out.mkdir(parents=True, exist_ok=True)

    manifest = {
        "source_processed_dir": str(processed_dir),
        "items": []
    }

    for i in range(pair_count):
        img = images[i]
        prompt = prompts[i] if i < len(prompts) else None
        name = img.name
        base = img.stem

        # copy image
        dest_img = images_out / name
        shutil.copy2(img, dest_img)

        # get image size
        try:
            with Image.open(img) as im:
                width, height = im.size
        except Exception:
            width = None
            height = None

        if not prompt:
            # fallback prompt based on filename
            prompt = f"Revive and subtly animate the photograph '{name}'. Emphasize natural colors and a warm cinematic style."

        meta = {
            "image": f"images/{name}",
            "prompt": prompt,
            "fps": fps,
            "duration": duration,
            "seed": seed,
            "width": width,
            "height": height
        }

        json_path = prompts_out / f"{base}.json"
        json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

        manifest["items"].append({
            "image": str(dest_img),
            "prompt_json": str(json_path),
            "meta": meta
        })

        logging.info("Packed %s -> %s", img, dest_img)

    # If there are extra images without prompts (when prompt_state shorter), pack them as well
    if pair_count < n_images:
        for i in range(pair_count, n_images):
            img = images[i]
            name = img.name
            base = img.stem
            dest_img = images_out / name
            shutil.copy2(img, dest_img)
            try:
                with Image.open(img) as im:
                    width, height = im.size
            except Exception:
                width = None
                height = None
            prompt = f"Revive and subtly animate the photograph '{name}'. Emphasize natural colors and a warm cinematic style."
            meta = {
                "image": f"images/{name}",
                "prompt": prompt,
                "fps": fps,
                "duration": duration,
                "seed": seed,
                "width": width,
                "height": height
            }
            json_path = prompts_out / f"{base}.json"
            json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            manifest["items"].append({
                "image": str(dest_img),
                "prompt_json": str(json_path),
                "meta": meta
            })
            logging.info("Packed (no prompt) %s -> %s", img, dest_img)

    # write manifest
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    logging.info("Exported %d items to %s", len(manifest["items"]), out)
    logging.info("Manifest written to %s", manifest_path)


if __name__ == '__main__':
    main()
