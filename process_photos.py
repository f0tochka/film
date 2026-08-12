#!/usr/bin/env python3
"""
Pipeline for processing photos -> animated 3s videos -> concatenated output.

Usage: python process_photos.py --config config.yaml

Behavior:
 - Reads images from input_dir
 - For each image:
    1) Crop the photograph (detect rectangular photo within picture). If no document contour found, falls back to center crop.
    2) If grayscale, optionally colorize (uses simple heuristic colorization or external colorization model if provided in config).
    3) Generate a prompt for model (local Qwen via ollama) using PromptManager. If OLLAMA_CMD is configured it will be run; otherwise a local prompt is generated.
    4) Create a 3-second animation using either an external Kandinsky command (KANDINSKY_CMD in config) or a built-in Ken Burns style animator.
 - Saves per-image videos into output_dir/videos and finally concatenates them into output_dir/all_videos_concatenated.mp4

The script is intentionally conservative about external integrations: it supports running CLI templates defined in the config (OLLAMA_CMD, KANDINSKY_CMD). If those are not set, it uses internal fallbacks so the pipeline can run without those models for testing.

Designed to be configurable through config.yaml.
"""

import argparse
import os
import sys
import yaml
import logging
import shutil
import subprocess
import json
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
from PIL import Image

# HTTP requests (for Ollama HTTP API)
import requests

# lazy optional imports for local captioning (BLIP)
try:
    import torch
    from transformers import BlipProcessor, BlipForConditionalGeneration
    _HAS_BLIP = True
except Exception:
    _HAS_BLIP = False

# moviepy used for concatenation
try:
    from moviepy.editor import VideoFileClip, concatenate_videoclips
except Exception:
    VideoFileClip = None
    concatenate_videoclips = None


# ---- Optional local captioner (BLIP) support ----
class Captioner:
    """Lazy loader for a BLIP captioning model (optional)."""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if _HAS_BLIP and torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    def load(self):
        if not _HAS_BLIP:
            raise RuntimeError("transformers/torch not installed — cannot use local captioner. Install 'transformers' and 'torch' to enable BLIP captioning.")
        if self.processor is None:
            self.processor = BlipProcessor.from_pretrained(self.model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(self.model_name).to(self.device)

    def caption(self, image_path: Path) -> str:
        self.load()
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=64)
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption


# ---- Ollama HTTP helper (tolerant) ----
def call_ollama_http(server_url: str, model: str, prompt: str, timeout: int = 60) -> Optional[str]:
    """Call an Ollama-style HTTP endpoint. This function is tolerant to variations in responses.

    Expected generic endpoint: POST {server_url}/api/generate with JSON {"model":..., "prompt":...}
    But implementations vary; this helper tries to parse JSON when possible and falls back to text.
    """
    api_url = server_url.rstrip("/") + "/api/generate"
    payload = {"model": model, "prompt": prompt}
    try:
        resp = requests.post(api_url, json=payload, timeout=timeout)
    except Exception as e:
        logging.warning("Failed to reach Ollama HTTP API at %s: %s", api_url, e)
        return None

    # try parse json
    try:
        j = resp.json()
    except Exception:
        text = resp.text.strip()
        return text if text else None

    # Common fields: 'output', 'text', 'choices', 'result' — try them
    if isinstance(j, dict):
        for key in ("output", "text", "result", "choices", "outputs"):
            if key in j:
                val = j[key]
                if isinstance(val, list) and val:
                    # pick first item's text-like field
                    first = val[0]
                    if isinstance(first, dict):
                        for sub in ("text", "message", "content"):
                            if sub in first:
                                return first[sub]
                    elif isinstance(first, str):
                        return first
                elif isinstance(val, str):
                    return val
        # fallback: join all string values
        strings = []
        def collect_strings(x):
            if isinstance(x, str):
                strings.append(x)
            elif isinstance(x, dict):
                for v in x.values():
                    collect_strings(v)
            elif isinstance(x, list):
                for v in x:
                    collect_strings(v)
        collect_strings(j)
        return "\n".join(strings) if strings else None

    return None


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


class PromptManager:
    """Maintains and generates prompts that harmonize across a run.

    If an external OLLAMA_CMD is provided in config, that command template will be used to refine or generate a prompt.
    Otherwise a simple local prompt generator is used that references previous prompts.
    """

    def __init__(self, state_path: Path):
        self.state_path = state_path
        self.state = {"prompts": []}
        if state_path.exists():
            try:
                self.state = json.loads(state_path.read_text())
            except Exception:
                logging.warning("Could not read prompt state file, starting fresh")

    def add_prompt(self, prompt: str):
        self.state["prompts"].append(prompt)
        try:
            self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2))
        except Exception:
            logging.warning("Could not persist prompt state")

    def generate(self, image_path: Path, idx: int, config: dict, caption: Optional[str] = None) -> str:
        # Basic prompt skeleton
        base = (
            "Revive this vintage photograph: restore natural colors, enhance facial details if present, "
            "preserve film-like grain, and create a subtle, tasteful animation suitable for a 3-second loop."
        )

        # incorporate provided caption (from local captioner) so prompts are image-aware
        if caption:
            base = f"Image description: {caption}. " + base

        # incorporate previous prompts to keep style
        prev = self.state.get("prompts", [])
        if prev:
            # include last prompt's stylistic tail
            tail = prev[-1]
            base += f" Continue in the style of: {tail}"

        # allow config overrides
        extra = config.get("prompt_extra", "")
        if extra:
            base += " " + extra

        prompt = f"{base} (source image: {image_path.name}, index: {idx})"

        # If an external ollama command template is provided, optionally call it to refine the prompt
        ollama_cmd = config.get("ollama_cmd")
        if ollama_cmd:
            cmd = ollama_cmd.format(model=config.get("ollama_model", "qwen"), image=str(image_path), prompt=prompt)
            try:
                logging.info("Running OLLAMA_CMD to refine prompt: %s", cmd)
                res = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
                out = res.stdout.strip() or res.stderr.strip()
                if out:
                    # allow the external model to return a prompt string (first line)
                    refined = out.splitlines()[0]
                    prompt = refined
            except subprocess.CalledProcessError as e:
                logging.warning("OLLAMA_CMD failed: %s", e)

        # If configured to use Ollama HTTP API, call it to refine/generate a prompt (tolerant helper)
        if config.get("use_ollama_http"):
            server = config.get("ollama_server_url")
            model = config.get("ollama_model")
            if server and model:
                logging.info("Calling Ollama HTTP API at %s to refine prompt", server)
                refined = call_ollama_http(server, model, prompt, timeout=config.get("ollama_timeout", 60))
                if refined:
                    prompt = refined

        self.add_prompt(prompt)
        return prompt


# ---- Image preprocessing ----

def read_image_cv(path: Path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return img


def write_image_cv(path: Path, img):
    # use imencode + tofile to support unicode paths on Windows/mac
    ext = Path(path).suffix or ".jpg"
    res, buf = cv2.imencode(ext, img)
    if not res:
        raise RuntimeError("Failed to encode image")
    buf.tofile(str(path))


def detect_document_and_crop(img: np.ndarray) -> Optional[np.ndarray]:
    """Detect the largest quadrilateral (assumed to be the photo) and warp/crop it."""
    orig = img.copy()
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            # order points
            rect = order_points(pts)
            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = int(max(widthA, widthB))
            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = int(max(heightA, heightB))
            dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warp = cv2.warpPerspective(orig, M, (maxWidth, maxHeight))
            return warp

    return None


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def center_crop(img: np.ndarray, proportion: float = 0.85) -> np.ndarray:
    h, w = img.shape[:2]
    new_h = int(h * proportion)
    new_w = int(w * proportion)
    start_h = max(0, (h - new_h) // 2)
    start_w = max(0, (w - new_w) // 2)
    return img[start_h:start_h + new_h, start_w:start_w + new_w]


def ensure_color(img: np.ndarray, config: dict) -> np.ndarray:
    # If grayscale
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        logging.info("Image detected as grayscale; attempting to colorize")
        # try external colorize command if provided
        colorize_cmd = config.get("colorize_cmd")
        if colorize_cmd:
            # expects the command to take input and output path placeholders
            tmp_in = "__tmp_in_convert.jpg"
            tmp_out = "__tmp_out_convert.jpg"
            write_image_cv(tmp_in, img)
            cmd = colorize_cmd.format(input=tmp_in, output=tmp_out)
            try:
                subprocess.run(cmd, shell=True, check=True)
                out = read_image_cv(Path(tmp_out))
                # cleanup
                Path(tmp_in).unlink(missing_ok=True)
                Path(tmp_out).unlink(missing_ok=True)
                return out
            except Exception as e:
                logging.warning("External colorize failed: %s", e)
                # fallback
        # fallback naive colorization: apply a colormap to equalized gray
        gray = img if img.ndim == 2 else img[:, :, 0]
        eq = cv2.equalizeHist(gray)
        colored = cv2.applyColorMap(eq, cv2.COLORMAP_PINK)
        return colored
    else:
        return img


# ---- Animation ----

def animate_with_builtin_ken_burns(image: np.ndarray, out_path: Path, duration: float = 3.0, fps: int = 30):
    """Create a simple Ken Burns style animation (pan + zoom) and write to out_path using OpenCV VideoWriter.

    This serves as a fallback when no external video model is available.
    """
    h, w = image.shape[:2]
    total_frames = int(duration * fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    # zoom from 1.05 -> 1.0 and slight pan
    for i in range(total_frames):
        t = i / max(1, total_frames - 1)
        zoom = 1.05 - 0.05 * t
        dx = int((w * 0.02) * (t - 0.5))
        dy = int((h * 0.02) * (0.5 - t))
        center_x, center_y = w // 2 + dx, h // 2 + dy
        new_w = int(w / zoom)
        new_h = int(h / zoom)
        x1 = max(0, center_x - new_w // 2)
        y1 = max(0, center_y - new_h // 2)
        x2 = min(w, x1 + new_w)
        y2 = min(h, y1 + new_h)
        crop = image[y1:y2, x1:x2]
        frame = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

        # slight color oscillation to simulate subtle motion
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.02 * np.sin(2 * np.pi * t)), 0, 255)
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        writer.write(frame)

    writer.release()


def run_external_kandinsky(cmd_template: str, model: str, prompt: str, input_image: Path, out_video: Path) -> bool:
    cmd = cmd_template.format(model=model, prompt=prompt, image=str(input_image), output=str(out_video))
    logging.info("Running Kandinsky command: %s", cmd)
    try:
        subprocess.run(cmd, shell=True, check=True)
        return out_video.exists()
    except subprocess.CalledProcessError as e:
        logging.warning("Kandinsky command failed: %s", e)
        return False


# ---- Main pipeline ----

def process_one(image_path: Path, out_videos_dir: Path, processed_dir: Path, idx: int, prompt_manager: PromptManager, config: dict) -> Optional[Path]:
    logging.info("Processing %s", image_path)
    img = read_image_cv(image_path)
    if img is None:
        logging.error("Failed to read %s", image_path)
        return None

    # try document detect + crop
    cropped = detect_document_and_crop(img)
    if cropped is None:
        logging.info("Document contour not found for %s; using center crop", image_path)
        cropped = center_crop(img, proportion=config.get("center_crop_proportion", 0.85))

    # ensure color
    colored = ensure_color(cropped, config)

    # save processed image
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / f"{image_path.stem}_processed.jpg"
    write_image_cv(processed_path, colored)

    # generate prompt (optionally use local captioner to make prompt image-aware)
    caption = None
    if config.get("use_blip"):
        try:
            if not hasattr(process_one, "_captioner"):
                process_one._captioner = Captioner(config.get("blip_model_name", "Salesforce/blip-image-captioning-base"))
            caption = process_one._captioner.caption(processed_path)
            logging.info("Generated caption for %s: %s", image_path.name, caption)
        except Exception as e:
            logging.warning("BLIP captioning failed for %s: %s", image_path, e)
            caption = None

    prompt = prompt_manager.generate(processed_path, idx, config, caption=caption)

    # produce animation video
    out_videos_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_videos_dir / f"{image_path.stem}.mp4"

    # try external Kandinsky if configured
    kandinsky_cmd = config.get("kandinsky_cmd")
    kandinsky_model = config.get("kandinsky_model")
    fps = config.get("fps", 30)

    success = False
    if kandinsky_cmd and kandinsky_model:
        success = run_external_kandinsky(kandinsky_cmd, kandinsky_model, prompt, processed_path, video_path)

    if not success:
        # fallback to builtin
        logging.info("Using builtin Ken Burns animation for %s", image_path)
        animate_with_builtin_ken_burns(colored, video_path, duration=config.get("duration", 3.0), fps=fps)

    if video_path.exists():
        logging.info("Saved video to %s", video_path)
        return video_path
    else:
        logging.error("Video production failed for %s", image_path)
        return None


def concatenate_videos(video_paths: List[Path], out_path: Path):
    if not video_paths:
        logging.error("No videos to concatenate")
        return

    if VideoFileClip is None or concatenate_videoclips is None:
        logging.warning("moviepy not available; trying ffmpeg concat")
        # try ffmpeg concat via a file list
        list_file = out_path.parent / "concat_list.txt"
        with open(list_file, "w", encoding="utf-8") as f:
            for p in video_paths:
                f.write(f"file '{p.absolute()}'\n")
        cmd = f"ffmpeg -y -f concat -safe 0 -i '{list_file}' -c copy '{out_path}'"
        subprocess.run(cmd, shell=True, check=True)
        list_file.unlink(missing_ok=True)
        return

    clips = [VideoFileClip(str(p)) for p in video_paths]
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(str(out_path), codec="libx264")
    for c in clips:
        c.close()
    final.close()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    return data


def find_images(input_dir: Path) -> List[Path]:
    exts = [".jpg", ".jpeg", ".png", ".tiff", ".bmp"]
    files = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in exts]
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml", help="Path to config yaml")
    args = p.parse_args()

    config = load_config(Path(args.config))

    input_dir = Path(config.get("input_dir", "input"))
    output_dir = Path(config.get("output_dir", "output"))
    processed_dir = Path(config.get("processed_dir", "processed"))
    out_videos_dir = output_dir / "videos"
    concat_out = output_dir / config.get("concatenated_filename", "all_videos_concatenated.mp4")

    prompt_state = Path(config.get("prompt_state_file", "prompt_state.json"))
    pm = PromptManager(prompt_state)

    # If configured, perform a quick Ollama HTTP availability and model test before processing images.
    if config.get("use_ollama_http"):
        server = config.get("ollama_server_url")
        model = config.get("ollama_model")
        timeout = config.get("ollama_timeout", 10)
        if not server or not model:
            logging.error("use_ollama_http is true but ollama_server_url or ollama_model is not set in config")
            sys.exit(1)
        logging.info("Testing Ollama HTTP API at %s for model %s", server, model)
        test_prompt = "System check: please respond briefly with OK to confirm model is available."
        try:
            resp = call_ollama_http(server, model, test_prompt, timeout=timeout)
            if not resp:
                logging.error("Ollama HTTP API responded but returned empty output. Check server/model.")
                sys.exit(1)
            logging.info("Ollama test response (truncated): %s", (resp or "").splitlines()[0][:200])
        except Exception as e:
            logging.error("Failed to call Ollama HTTP API: %s", e)
            sys.exit(1)

    images = find_images(input_dir)
    logging.info("Found %d images in %s", len(images), input_dir)

    video_paths = []
    for idx, img_path in enumerate(images, start=1):
        v = process_one(img_path, out_videos_dir, Path(processed_dir), idx, pm, config)
        if v:
            video_paths.append(v)

    if video_paths:
        output_dir.mkdir(parents=True, exist_ok=True)
        logging.info("Concatenating %d videos to %s", len(video_paths), concat_out)
        try:
            concatenate_videos(video_paths, concat_out)
            logging.info("Concatenated video saved to %s", concat_out)
        except Exception as e:
            logging.error("Failed to concatenate videos: %s", e)
    else:
        logging.info("No videos produced")


if __name__ == '__main__':
    main()
