#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2  # type: ignore
from mss import mss  # type: ignore
"""
Keyboard input is imported lazily to avoid requiring an X server when
invoking --help or other non-execution paths in headless environments.
"""


# ----------------------------
# Data models
# ----------------------------


@dataclass
class Rectangle:
    x: int
    y: int
    width: int
    height: int

    @property
    def xywh(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


@dataclass
class Receptor:
    name: str
    x: int
    y: int


@dataclass
class CalibrationConfig:
    roi: Rectangle
    receptors: Dict[str, Tuple[int, int]]  # name -> (x, y) within ROI

    def to_dict(self) -> Dict:
        return {
            "roi": {
                "x": self.roi.x,
                "y": self.roi.y,
                "width": self.roi.width,
                "height": self.roi.height,
            },
            "receptors": self.receptors,
        }

    @staticmethod
    def from_dict(data: Dict) -> "CalibrationConfig":
        roi_data = data["roi"]
        roi = Rectangle(
            int(roi_data["x"]), int(roi_data["y"]), int(roi_data["width"]), int(roi_data["height"])
        )
        receptors_dict: Dict[str, Tuple[int, int]] = {}
        for name, coords in data["receptors"].items():
            x, y = coords
            receptors_dict[name] = (int(x), int(y))
        return CalibrationConfig(roi=roi, receptors=receptors_dict)


# ----------------------------
# Utility functions
# ----------------------------


def parse_xy(s: str) -> Tuple[int, int]:
    parts = s.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected 'x,y' format")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("x and y must be integers") from exc


def parse_xywh(s: str) -> Tuple[int, int, int, int]:
    parts = s.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Expected 'x,y,w,h' format")
    try:
        return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("x,y,w,h must be integers") from exc


# ----------------------------
# Calibration helpers (optional GUI usage)
# ----------------------------


def select_roi_interactive(sct: mss, monitor_index: int) -> Rectangle:
    """Open a single-frame screenshot and let user draw an ROI rectangle."""
    monitor = sct.monitors[monitor_index]
    img = np.array(sct.grab(monitor))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Using OpenCV's built-in ROI selector
    selection = cv2.selectROI("Select FNF ROI (ESC/ENTER to confirm)", img_bgr, False, False)
    cv2.destroyAllWindows()
    x, y, w, h = map(int, selection)
    if w == 0 or h == 0:
        raise RuntimeError("ROI selection cancelled or invalid")
    return Rectangle(x, y, w, h)


def click_receptors_interactive(roi_img: np.ndarray) -> Dict[str, Tuple[int, int]]:
    """Ask user to click 4 receptor centers in order: left, down, up, right."""
    instructions = (
        "Click receptors in order: LEFT, DOWN, UP, RIGHT. Press 'r' to reset, 'q' to cancel."
    )
    clone = roi_img.copy()
    window_name = "Click 4 Receptors"
    clicked: List[Tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):  # noqa: ARG001
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        display = clone.copy()
        for idx, (cx, cy) in enumerate(clicked):
            cv2.circle(display, (cx, cy), 8, (0, 255, 0), 2)
            cv2.putText(display, str(idx + 1), (cx + 10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(
            display,
            instructions,
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window_name, display)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(window_name)
            raise RuntimeError("Receptor clicking cancelled by user")
        if key == ord("r"):
            clicked = []
        if len(clicked) >= 4:
            break

    cv2.destroyWindow(window_name)

    names = ["left", "down", "up", "right"]
    return {name: clicked[i] for i, name in enumerate(names)}


# ----------------------------
# Detection and keypress bot
# ----------------------------


class FnfBot:
    def __init__(
        self,
        roi: Rectangle,
        receptors: List[Receptor],
        monitor_index: int,
        window_size_px: int,
        sensitivity: float,
        cooldown_ms: int,
        tap_ms: int,
        max_fps: int,
        debug: bool,
        dry_run: bool,
    ) -> None:
        self.roi = roi
        self.receptors = receptors
        self.monitor_index = monitor_index
        self.window_size_px = window_size_px
        self.sensitivity = sensitivity
        self.cooldown_ms = cooldown_ms
        self.tap_ms = tap_ms
        self.max_fps = max_fps
        self.debug = debug
        self.dry_run = dry_run

        # Lazily initialize keyboard backend only if needed
        self.keyboard = None
        self._key_enum = None
        if not self.dry_run:
            try:
                from pynput.keyboard import Controller as KeyboardController, Key as PynputKey  # type: ignore
                self.keyboard = KeyboardController()
                self._key_enum = PynputKey
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(
                    "Keyboard backend unavailable. Ensure an X server is running or use --dry-run.\n"
                    f"Underlying error: {exc}"
                )
        self.mss_ctx = mss()

        # State per receptor
        self.baseline_edges: Dict[str, float] = {r.name: 0.0 for r in receptors}
        self.prev_value: Dict[str, float] = {r.name: 0.0 for r in receptors}
        self.last_press_ms: Dict[str, float] = {r.name: 0.0 for r in receptors}

        # Draw colors for debug
        self.debug_colors: Dict[str, Tuple[int, int, int]] = {
            "left": (0, 0, 255),  # Red
            "down": (255, 0, 0),  # Blue
            "up": (0, 255, 0),    # Green
            "right": (0, 255, 255),  # Yellow
        }

    def _grab_roi(self) -> np.ndarray:
        """Capture the configured ROI and return a BGR image."""
        # Build global monitor rect, then extract our ROI by specifying top/left/width/height
        monitor = {
            "top": self.roi.y,
            "left": self.roi.x,
            "width": self.roi.width,
            "height": self.roi.height,
            "mon": self.monitor_index,
        }
        raw = self.mss_ctx.grab(monitor)
        img = np.array(raw)  # BGRA
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    @staticmethod
    def _compute_edges(image_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        # Slight blur helps denoise
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, threshold1=50, threshold2=150)
        return edges

    def _window_slice(self, cx: int, cy: int, edges: np.ndarray) -> np.ndarray:
        half = self.window_size_px // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(edges.shape[1], cx + half)
        y1 = min(edges.shape[0], cy + half)
        return edges[y0:y1, x0:x1]

    def _should_press(self, name: str, value: float, now_ms: float) -> bool:
        # Update baseline with EMA
        if self.baseline_edges[name] == 0.0:
            self.baseline_edges[name] = value
        else:
            self.baseline_edges[name] = 0.90 * self.baseline_edges[name] + 0.10 * value

        threshold = self.baseline_edges[name] + self.sensitivity
        rising = self.prev_value[name] <= threshold and value > threshold
        cooldown_ok = (now_ms - self.last_press_ms[name]) >= self.cooldown_ms
        self.prev_value[name] = value
        return rising and cooldown_ok

    def _press_key_async(self, keycode) -> None:
        if self.dry_run:
            return

        def tap():
            try:
                self.keyboard.press(keycode)
                time.sleep(self.tap_ms / 1000.0)
            finally:
                self.keyboard.release(keycode)

        threading.Thread(target=tap, daemon=True).start()

    def _name_to_key(self, name: str):
        if self.dry_run:
            return name
        assert self._key_enum is not None, "Key enum not initialized"
        mapping = {
            "left": self._key_enum.left,
            "down": self._key_enum.down,
            "up": self._key_enum.up,
            "right": self._key_enum.right,
        }
        return mapping[name]

    def run(self) -> None:
        frame_interval = 1.0 / float(self.max_fps)
        last_time = time.perf_counter()
        try:
            while True:
                frame_start = time.perf_counter()
                now_ms = frame_start * 1000.0

                roi_bgr = self._grab_roi()
                edges = self._compute_edges(roi_bgr)

                if self.debug:
                    debug_display = roi_bgr.copy()

                for receptor in self.receptors:
                    window = self._window_slice(receptor.x, receptor.y, edges)
                    value = float(np.sum(window) / 255.0)  # edge pixels count-ish
                    if self._should_press(receptor.name, value, now_ms):
                        keycode = self._name_to_key(receptor.name)
                        self._press_key_async(keycode)
                        self.last_press_ms[receptor.name] = now_ms

                    if self.debug:
                        half = self.window_size_px // 2
                        top_left = (max(0, receptor.x - half), max(0, receptor.y - half))
                        bottom_right = (
                            min(roi_bgr.shape[1] - 1, receptor.x + half),
                            min(roi_bgr.shape[0] - 1, receptor.y + half),
                        )
                        cv2.rectangle(debug_display, top_left, bottom_right, self.debug_colors.get(receptor.name, (255, 255, 255)), 1)
                        text = f"{receptor.name}: {value:.0f} thr~{self.baseline_edges[receptor.name] + self.sensitivity:.0f}"
                        cv2.putText(
                            debug_display,
                            text,
                            (top_left[0], max(15, top_left[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            1,
                        )

                if self.debug:
                    cv2.imshow("FNF Bot Debug", debug_display)
                    # Use small waitKey to keep window responsive
                    cv2.waitKey(1)

                # FPS limiting
                elapsed = time.perf_counter() - frame_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                last_time = frame_start
        except KeyboardInterrupt:
            pass
        finally:
            if self.debug:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass


# ----------------------------
# CLI
# ----------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Friday Night Funkin bot: captures screen ROI and simulates arrow key presses when notes hit receptors.\n"
            "Use --calibrate for interactive ROI + receptor setup (requires GUI).\n"
            "Otherwise provide --roi and --receptors manually or via --config."
        )
    )

    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (mss). 1 is primary monitor.")
    parser.add_argument("--roi", type=parse_xywh, help="ROI rectangle as 'x,y,w,h' in screen coords")
    parser.add_argument(
        "--receptors",
        nargs=4,
        type=parse_xy,
        help="Four receptor centers within ROI as 'x,y' in order: left down up right",
    )
    parser.add_argument("--config", type=str, help="Path to JSON config from calibration")
    parser.add_argument("--save-config", type=str, help="Path to save calibration JSON (used with --calibrate)")
    parser.add_argument("--calibrate", action="store_true", help="Interactive calibration to select ROI and receptors")

    parser.add_argument("--window-size", type=int, default=26, help="Receptor window size in pixels")
    parser.add_argument("--sensitivity", type=float, default=350.0, help="Edge sum above baseline to trigger")
    parser.add_argument("--cooldown-ms", type=int, default=85, help="Minimum ms between presses per receptor")
    parser.add_argument("--tap-ms", type=int, default=30, help="How long to hold key down (ms)")
    parser.add_argument("--max-fps", type=int, default=120, help="Max processing frames per second")
    parser.add_argument("--debug", action="store_true", help="Show debug window with overlays")
    parser.add_argument("--dry-run", action="store_true", help="Do not send keypresses, only visualize/log")

    return parser


def load_config(path: Path) -> CalibrationConfig:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return CalibrationConfig.from_dict(data)


def save_config(path: Path, cfg: CalibrationConfig) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)


def perform_calibration(args: argparse.Namespace) -> CalibrationConfig:
    with mss() as sct:
        roi_rect = select_roi_interactive(sct, args.monitor)
        # Grab ROI once for receptor clicking
        monitor = {"top": roi_rect.y, "left": roi_rect.x, "width": roi_rect.width, "height": roi_rect.height, "mon": args.monitor}
        roi_img = np.array(sct.grab(monitor))
        roi_bgr = cv2.cvtColor(roi_img, cv2.COLOR_BGRA2BGR)
        receptors = click_receptors_interactive(roi_bgr)
        return CalibrationConfig(roi=roi_rect, receptors=receptors)


def main() -> None:
    args = build_arg_parser().parse_args()

    # Resolve configuration
    cfg: Optional[CalibrationConfig] = None

    if args.calibrate:
        cfg = perform_calibration(args)
        if args.save_config:
            save_config(Path(args.save_config), cfg)
        # If only calibrating, we still fall through and run the bot with the calibrated values

    if cfg is None and args.config:
        cfg = load_config(Path(args.config))

    if cfg is None:
        if args.roi and args.receptors:
            roi_x, roi_y, roi_w, roi_h = args.roi
            roi = Rectangle(roi_x, roi_y, roi_w, roi_h)
            names = ["left", "down", "up", "right"]
            receptors_map = {names[i]: args.receptors[i] for i in range(4)}
            cfg = CalibrationConfig(roi=roi, receptors=receptors_map)
        else:
            raise SystemExit(
                "Either use --calibrate, or provide both --roi and --receptors, or use --config."
            )

    receptors_list = [Receptor(name=k, x=v[0], y=v[1]) for k, v in cfg.receptors.items()]

    bot = FnfBot(
        roi=cfg.roi,
        receptors=receptors_list,
        monitor_index=args.monitor,
        window_size_px=args.window_size,
        sensitivity=args.sensitivity,
        cooldown_ms=args.cooldown_ms,
        tap_ms=args.tap_ms,
        max_fps=args.max_fps,
        debug=args.debug,
        dry_run=args.dry_run,
    )

    print(
        "Starting FNF bot with ROI=({}, {}, {}, {}), window={}px, sens={}, cooldown={}ms, tap={}ms, fps={}".format(
            cfg.roi.x,
            cfg.roi.y,
            cfg.roi.width,
            cfg.roi.height,
            args.window_size,
            args.sensitivity,
            args.cooldown_ms,
            args.tap_ms,
            args.max_fps,
        )
    )
    if args.dry_run:
        print("Dry-run mode: no keypresses will be sent.")

    bot.run()


if __name__ == "__main__":
    main()
