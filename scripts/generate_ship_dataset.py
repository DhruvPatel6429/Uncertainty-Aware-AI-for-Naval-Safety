"""Synthetic ship image dataset generator.

Generates actual PNG images of 5 ship classes for training and evaluation.
Each image is a 64×64 RGB rendering of a ship silhouette on an ocean background,
with class-specific hull shapes, superstructure details, and augmentation.

This dataset is SYNTHETIC — the ships are procedurally drawn, not photographs.
It is suitable for:
- Framework validation (training pipeline, evaluation harness, UQ methods)
- Demonstrating the full train → calibrate → evaluate → report pipeline
- Producing REAL (not illustrative) evaluation metrics

It is NOT suitable for:
- Real-world deployment
- Claims about performance on actual maritime imagery
- Publication as a maritime benchmark

Classes:
- cargo: long horizontal hull with container blocks
- tanker: long horizontal hull with rounded superstructure
- passenger: medium hull with tall multi-deck superstructure
- fishing: small hull with mast and boom
- naval: medium pointed hull with gun turret

Each class has 10 "vessels" with 20 frames each = 200 images per class,
1000 total images. Vessel-aware splitting ensures no vessel appears in
both train and test.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ─── Ship class definitions ───

SHIP_CLASSES = ["cargo", "tanker", "passenger", "fishing", "naval"]

CLASS_COLORS = {
    "cargo":    {"hull": (60, 60, 70),   "deck": (80, 80, 90),   "detail": (200, 180, 100)},
    "tanker":   {"hull": (50, 50, 60),   "deck": (70, 70, 80),   "detail": (180, 160, 80)},
    "passenger": {"hull": (80, 80, 90),  "deck": (200, 200, 210), "detail": (150, 150, 160)},
    "fishing":  {"hull": (100, 80, 60),  "deck": (120, 100, 80),  "detail": (200, 150, 100)},
    "naval":    {"hull": (40, 50, 45),   "deck": (50, 60, 55),   "detail": (100, 100, 100)},
}


def generate_ocean_background(size: int = 64, sea_state: int = 2, rng=None) -> Image.Image:
    """Generate an ocean background image.

    sea_state 0-5 controls wave intensity.
    """
    if rng is None:
        rng = np.random.default_rng()

    img = Image.new("RGB", (size, size))
    pixels = img.load()

    for y in range(size):
        for x in range(size):
            if y < size // 3:
                # Sky — gradient from light to darker
                t = y / (size // 3)
                r = int(180 - t * 40)
                g = int(200 - t * 30)
                b = int(230 - t * 20)
            else:
                # Sea — waves based on sea_state
                wave_amp = sea_state * 2
                wave = int(np.sin(x * 0.3 + y * 0.1) * wave_amp)
                base = 40 + wave
                t = (y - size // 3) / (2 * size // 3)
                r = int(max(20, base - t * 10))
                g = int(max(40, base + 20 - t * 10))
                b = int(max(60, base + 40 - t * 5))

            # Add noise
            noise = int(rng.normal(0, 5))
            r = max(0, min(255, r + noise))
            g = max(0, min(255, g + noise))
            b = max(0, min(255, b + noise))

            pixels[x, y] = (r, g, b)

    # Slight blur for realism
    if sea_state > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    return img


def draw_cargo_ship(img: ImageDraw.Draw, cx: int, cy: int, scale: float, colors: dict, rng):
    """Draw a cargo vessel — long hull with container blocks."""
    hull_w = int(40 * scale)
    hull_h = int(8 * scale)
    x0 = cx - hull_w // 2
    y0 = cy - hull_h // 2
    # Hull
    img.rectangle([x0, y0, x0 + hull_w, y0 + hull_h], fill=colors["hull"])
    # Container blocks on deck
    n_containers = 4
    container_w = hull_w // (n_containers + 1)
    for i in range(n_containers):
        cx_c = x0 + (i + 1) * container_w
        cy_c = y0 - int(4 * scale)
        container_color = (
            int(rng.integers(100, 220)),
            int(rng.integers(80, 180)),
            int(rng.integers(60, 140)),
        )
        img.rectangle(
            [cx_c - container_w // 2, cy_c, cx_c + container_w // 2, cy_c + int(6 * scale)],
            fill=container_color,
        )
    # Bridge (small white block at rear)
    bridge_x = x0 + hull_w - int(6 * scale)
    img.rectangle([bridge_x, y0 - int(8 * scale), bridge_x + int(5 * scale), y0], fill=(220, 220, 220))


def draw_tanker_ship(img: ImageDraw.Draw, cx: int, cy: int, scale: float, colors: dict, rng):
    """Draw a tanker — long hull with rounded superstructure at rear."""
    hull_w = int(44 * scale)
    hull_h = int(7 * scale)
    x0 = cx - hull_w // 2
    y0 = cy - hull_h // 2
    # Hull
    img.rectangle([x0, y0, x0 + hull_w, y0 + hull_h], fill=colors["hull"])
    # Deck piping (thin lines)
    for i in range(5):
        px = x0 + int(hull_w * (0.2 + i * 0.15))
        img.line([(px, y0), (px, y0 - int(3 * scale))], fill=colors["detail"], width=1)
    # Superstructure at rear
    ss_x = x0 + hull_w - int(10 * scale)
    img.rectangle([ss_x, y0 - int(10 * scale), ss_x + int(8 * scale), y0], fill=colors["deck"])
    # Funnel
    img.rectangle([ss_x + int(2 * scale), y0 - int(14 * scale), ss_x + int(5 * scale), y0 - int(10 * scale)], fill=(180, 180, 180))


def draw_passenger_ship(img: ImageDraw.Draw, cx: int, cy: int, scale: float, colors: dict, rng):
    """Draw a passenger vessel — medium hull with tall multi-deck superstructure."""
    hull_w = int(30 * scale)
    hull_h = int(7 * scale)
    x0 = cx - hull_w // 2
    y0 = cy - hull_h // 2
    # Hull
    img.rectangle([x0, y0, x0 + hull_w, y0 + hull_h], fill=colors["hull"])
    # Tall multi-deck superstructure
    ss_w = int(22 * scale)
    ss_h = int(16 * scale)
    ss_x = cx - ss_w // 2
    ss_y = y0 - ss_h
    img.rectangle([ss_x, ss_y, ss_x + ss_w, ss_y + ss_h], fill=colors["deck"])
    # Windows (rows of small rectangles)
    for row in range(3):
        wy = ss_y + int(3 * scale) + row * int(4 * scale)
        for col in range(5):
            wx = ss_x + int(2 * scale) + col * int(4 * scale)
            img.rectangle([wx, wy, wx + int(2 * scale), wy + int(2 * scale)], fill=(180, 220, 240))
    # Funnel
    img.rectangle([cx - int(2 * scale), ss_y - int(4 * scale), cx + int(2 * scale), ss_y], fill=(200, 200, 200))


def draw_fishing_ship(img: ImageDraw.Draw, cx: int, cy: int, scale: float, colors: dict, rng):
    """Draw a fishing vessel — small hull with mast and boom."""
    hull_w = int(18 * scale)
    hull_h = int(5 * scale)
    x0 = cx - hull_w // 2
    y0 = cy - hull_h // 2
    # Hull — pointed bow
    bow = [(x0, y0), (x0 + hull_w, y0), (x0 + hull_w - int(3*scale), y0 + hull_h), (x0 + int(3*scale), y0 + hull_h)]
    img.polygon(bow, fill=colors["hull"])
    # Wheelhouse
    wh_w = int(6 * scale)
    wh_h = int(5 * scale)
    img.rectangle([cx - wh_w//2, y0 - wh_h, cx + wh_w//2, y0], fill=colors["deck"])
    # Mast
    img.line([(cx, y0 - wh_h), (cx, y0 - wh_h - int(10 * scale))], fill=colors["detail"], width=1)
    # Boom
    img.line([(cx, y0 - wh_h - int(5*scale)), (cx + int(8*scale), y0 - wh_h - int(3*scale))], fill=colors["detail"], width=1)


def draw_naval_ship(img: ImageDraw.Draw, cx: int, cy: int, scale: float, colors: dict, rng):
    """Draw a naval vessel — pointed hull with gun turret and mast."""
    hull_w = int(28 * scale)
    hull_h = int(6 * scale)
    x0 = cx - hull_w // 2
    y0 = cy - hull_h // 2
    # Pointed bow hull
    bow_points = [
        (x0, y0),
        (x0 + int(hull_w * 0.8), y0),
        (x0 + hull_w, cy),
        (x0 + int(hull_w * 0.8), y0 + hull_h),
        (x0, y0 + hull_h),
    ]
    img.polygon(bow_points, fill=colors["hull"])
    # Superstructure
    ss_w = int(10 * scale)
    ss_h = int(8 * scale)
    ss_x = cx - ss_w // 2
    img.rectangle([ss_x, y0 - ss_h, ss_x + ss_w, y0], fill=colors["deck"])
    # Gun turret (front)
    gun_x = x0 + int(hull_w * 0.2)
    img.rectangle([gun_x, y0 - int(3*scale), gun_x + int(4*scale), y0], fill=colors["detail"])
    img.line([(gun_x + int(2*scale), y0 - int(2*scale)), (gun_x + int(2*scale), y0 - int(8*scale))], fill=colors["detail"], width=1)
    # Mast
    img.line([(cx, y0 - ss_h), (cx, y0 - ss_h - int(6*scale))], fill=colors["detail"], width=1)


SHIP_DRAWERS = {
    "cargo": draw_cargo_ship,
    "tanker": draw_tanker_ship,
    "passenger": draw_passenger_ship,
    "fishing": draw_fishing_ship,
    "naval": draw_naval_ship,
}


def generate_ship_image(
    ship_class: str,
    vessel_id: int,
    frame_id: int,
    size: int = 64,
    seed: int = 0,
) -> Image.Image:
    """Generate a single ship image.

    Parameters
    ----------
    ship_class : str
        One of SHIP_CLASSES.
    vessel_id : int
        Vessel identifier (affects hull colour variation).
    frame_id : int
        Frame number (affects position and rotation — simulates video).
    size : int
        Image size in pixels.
    seed : int
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed + vessel_id * 1000 + frame_id)
    colors = CLASS_COLORS[ship_class]

    # Slight colour variation per vessel
    hull_variation = int(rng.normal(0, 10))
    colors = {
        k: tuple(max(0, min(255, c + hull_variation)) for c in v)
        for k, v in colors.items()
    }

    # Ocean background with random sea state
    sea_state = int(rng.integers(0, 4))
    img = generate_ocean_background(size, sea_state, rng)
    draw = ImageDraw.Draw(img)

    # Ship position — varies slightly per frame (simulates movement)
    cx = size // 2 + int(rng.normal(0, 3))
    cy = size // 2 + int(rng.normal(0, 2))
    # Scale variation
    scale = float(rng.uniform(0.8, 1.2))
    # Rotation — slight per-frame change
    angle = float(rng.normal(0, 5))

    # Draw ship
    drawer = SHIP_DRAWERS[ship_class]
    drawer(draw, cx, cy, scale, colors, rng)

    # Apply rotation
    if abs(angle) > 0.5:
        img = img.rotate(angle, expand=False, fillcolor=(0, 0, 0))

    # Apply brightness variation
    brightness = float(rng.uniform(0.7, 1.1))
    img_array = np.array(img).astype(np.float32)
    img_array = np.clip(img_array * brightness, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)

    # Add Gaussian noise
    noise = rng.normal(0, 3, (size, size, 3))
    img_array = np.clip(np.array(img).astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)

    return img


def generate_dataset(
    output_dir: str | Path = "data/ship_dataset",
    n_vessels_per_class: int = 10,
    n_frames_per_vessel: int = 20,
    size: int = 64,
    seed: int = 42,
) -> dict:
    """Generate the complete synthetic ship dataset.

    Structure:
        output_dir/
            cargo/
                vessel_000/
                    frame_000.png
                    frame_001.png
                    ...
                vessel_001/
                    ...
            tanker/
                ...
            ...

    Returns a summary dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    class_counts = {}

    for ship_class in SHIP_CLASSES:
        class_dir = output_dir / ship_class
        class_dir.mkdir(exist_ok=True)
        class_total = 0

        for vessel_id in range(n_vessels_per_class):
            vessel_dir = class_dir / f"vessel_{vessel_id:03d}"
            vessel_dir.mkdir(exist_ok=True)

            for frame_id in range(n_frames_per_vessel):
                img = generate_ship_image(
                    ship_class=ship_class,
                    vessel_id=vessel_id,
                    frame_id=frame_id,
                    size=size,
                    seed=seed,
                )
                img.save(vessel_dir / f"frame_{frame_id:03d}.png")
                class_total += 1
                total += 1

        class_counts[ship_class] = class_total

    summary = {
        "output_dir": str(output_dir),
        "n_classes": len(SHIP_CLASSES),
        "ship_classes": SHIP_CLASSES,
        "n_vessels_per_class": n_vessels_per_class,
        "n_frames_per_vessel": n_frames_per_vessel,
        "total_images": total,
        "class_counts": class_counts,
        "image_size": size,
        "seed": seed,
        "provenance": "synthetic",
        "description": (
            "Synthetic ship image dataset generated procedurally. "
            "Each image is a 64x64 RGB rendering of a ship silhouette on an ocean "
            "background with class-specific hull shapes and augmentation. "
            "Suitable for framework validation — NOT for real-world deployment claims."
        ),
    }

    # Save summary
    import json
    summary_path = output_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic ship image dataset")
    parser.add_argument("--output", type=str, default="data/ship_dataset")
    parser.add_argument("--vessels", type=int, default=10, help="Vessels per class")
    parser.add_argument("--frames", type=int, default=20, help="Frames per vessel")
    parser.add_argument("--size", type=int, default=64, help="Image size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Generating synthetic ship dataset at {args.output}...")
    summary = generate_dataset(
        output_dir=args.output,
        n_vessels_per_class=args.vessels,
        n_frames_per_vessel=args.frames,
        size=args.size,
        seed=args.seed,
    )
    print(f"\nDone! Generated {summary['total_images']} images across {summary['n_classes']} classes.")
    print(f"Class distribution: {summary['class_counts']}")
    print(f"Summary saved to: {args.output}/dataset_summary.json")
