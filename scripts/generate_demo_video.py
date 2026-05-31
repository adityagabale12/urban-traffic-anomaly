"""
scripts/generate_demo_video.py
================================
Generates a synthetic dashcam-style demo video for testing the pipeline
without real footage.

Anomalies injected:
  - Wrong-way vehicle (moves right-to-left against traffic)
  - Speeding vehicle  (moves at 3x normal speed)
  - Sudden stop       (vehicle halts abruptly at frame 80)
  - Crowd cluster     (8 pedestrians in a tight group)

Run:
    cd urban_traffic_anomaly
    python scripts/generate_demo_video.py
    python scripts/generate_demo_video.py --output data/raw/test.mp4 --frames 300
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Vehicle:
    x: float
    y: float
    vx: float
    vy: float
    width: int  = 60
    height: int = 32
    color: Tuple[int, int, int] = (86, 180, 233)
    label: str  = "car"
    is_anomaly: bool = False
    anomaly_type: str = ""

    def step(self, fw: int, fh: int) -> None:
        self.x += self.vx
        self.y += self.vy
        if self.x < -self.width:
            self.x = float(fw)
        elif self.x > fw:
            self.x = float(-self.width)
        self.y = max(self.height, min(fh - self.height, self.y))

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (
            int(self.x),
            int(self.y - self.height // 2),
            int(self.x + self.width),
            int(self.y + self.height // 2),
        )


def build_scene(fw: int, fh: int) -> List[Vehicle]:
    agents: List[Vehicle] = []
    # Normal vehicles
    for lane_y, speed in [(200, 4.5), (340, 3.8), (480, 5.2), (560, 4.0), (640, 3.5)]:
        agents.append(Vehicle(
            x=float(random.randint(0, fw)), y=float(lane_y),
            vx=speed, vy=0.0, color=(86, 180, 233), label="car",
        ))
    # Wrong-way
    agents.append(Vehicle(
        x=1100.0, y=340.0, vx=-4.2, vy=0.0,
        color=(0, 0, 200), label="car", is_anomaly=True, anomaly_type="WRONG WAY",
    ))
    # Speeding
    agents.append(Vehicle(
        x=50.0, y=200.0, vx=14.0, vy=0.0,
        width=70, height=38, color=(0, 200, 200),
        label="car", is_anomaly=True, anomaly_type="SPEEDING",
    ))
    # Sudden stop
    agents.append(Vehicle(
        x=200.0, y=480.0, vx=3.5, vy=0.0,
        color=(0, 140, 255), label="car", is_anomaly=True, anomaly_type="SUDDEN STOP",
    ))
    # Crowd
    for j in range(8):
        agents.append(Vehicle(
            x=700.0 + random.randint(-30, 30),
            y=600.0 + random.randint(-20, 20),
            vx=random.uniform(-0.4, 0.4),
            vy=random.uniform(-0.3, 0.3),
            width=18, height=38,
            color=(204, 121, 167),
            label="person",
            is_anomaly=(j == 0),
            anomaly_type="CROWD" if j == 0 else "",
        ))
    return agents


def draw_road(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    frame[:] = (42, 42, 42)
    for lane_y in [270, 410, 550]:
        for x in range(0, w, 55):
            cv2.line(frame, (x, lane_y), (x + 32, lane_y), (190, 190, 190), 2)
    cv2.line(frame, (0, 110), (w, 110), (210, 210, 210), 3)
    cv2.line(frame, (0, h - 50), (w, h - 50), (210, 210, 210), 3)


def draw_agent(frame: np.ndarray, agent: Vehicle, fi: int) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = agent.bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    if agent.is_anomaly and agent.anomaly_type:
        pulse = abs(math.sin(fi * 0.15))
        glow  = (0, int(50 * pulse), int(220 * pulse))
        cv2.rectangle(frame, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), glow, 4)
        cv2.putText(frame, agent.anomaly_type, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 60, 255), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), agent.color, 2)
    cv2.putText(frame, agent.label, (x1 + 2, y1 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)


def generate_demo_video(
    output_path: str = "data/raw/demo_traffic.mp4",
    frame_w: int = 1280,
    frame_h: int = 720,
    fps: int = 25,
    total_frames: int = 500,
) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise IOError(f"Cannot open VideoWriter: {output_path}")

    agents       = build_scene(frame_w, frame_h)
    stop_agent   = next(a for a in agents if a.anomaly_type == "SUDDEN STOP")

    print(f"Generating {total_frames} frames -> {output_path}")
    for fi in range(total_frames):
        frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        draw_road(frame)
        if fi >= 80:
            stop_agent.vx = 0.0
            stop_agent.vy = 0.0
        for agent in agents:
            agent.step(frame_w, frame_h)
            draw_agent(frame, agent, fi)
        cv2.putText(frame, f"SYNTHETIC DEMO | Frame {fi:04d}/{total_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 255, 160), 1, cv2.LINE_AA)
        writer.write(frame)
        if fi % 100 == 0:
            print(f"  {fi}/{total_frames} frames written")

    writer.release()
    abs_path = str(Path(output_path).resolve())
    print(f"Done: {abs_path}")
    return abs_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/demo_traffic.mp4")
    parser.add_argument("--width",  type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps",    type=int, default=25)
    parser.add_argument("--frames", type=int, default=500)
    args = parser.parse_args()
    generate_demo_video(args.output, args.width, args.height, args.fps, args.frames)
