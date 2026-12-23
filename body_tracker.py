"""Track your body, hands and a simple face live from a webcam, and use your hand
as a mouse.

    python body_tracker.py                    use the default webcam
    python body_tracker.py --camera 1         use another webcam
    python body_tracker.py --video clip.mp4   use a video file (no gestures)
    python body_tracker.py --csv out.csv      also save every point to a CSV
    python body_tracker.py --no-control       tracking only, no gestures

Gestures: hold an open palm up to take control, then
    quick pinch (thumb and index)  click; twice quickly to double-click
    pinch and move                 drag the window under the pointer
    point only the index finger    scroll: tilt it up or down, forward to stop
    hold a closed fist             minimize the window under the pointer

Keys (click the tracker window first): Q or Esc quits, G turns gestures on or
off, F shows/hides the face, A shows/hides joint angles.

All tracking happens on this computer. The only network use is downloading the
models (about 14 MB, from Google) the first time the script runs.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

# Must be set before importing cv2: avoids a slow webcam start on Windows.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

import window_control

FOLDER = Path(__file__).resolve().parent
MODEL_SITE = "https://storage.googleapis.com/mediapipe-models"
POSE_MODEL = FOLDER / "pose_landmarker_lite.task"
HAND_MODEL = FOLDER / "hand_landmarker.task"
MODELS = {
    POSE_MODEL: f"{MODEL_SITE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    HAND_MODEL: f"{MODEL_SITE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}
WINDOW = "Body tracker"
MIN_VISIBILITY = 0.5

# Colors are BGR, as OpenCV expects.
GREEN, ORANGE, BLUE = (90, 220, 90), (40, 150, 255), (255, 170, 60)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)

# Pose points 0-10 are the face and 17-22 are rough fingers, which the hand
# tracker does better.
POSE_LINES = [line for line in vision.PoseLandmarksConnections.POSE_LANDMARKS
              if not {line.start, line.end} & {*range(11), *range(17, 23)}]
FACE_LINES = [line for line in vision.PoseLandmarksConnections.POSE_LANDMARKS
              if line.start < 11 and line.end < 11]
HAND_LINES = vision.HandLandmarksConnections.HAND_CONNECTIONS

# The angle is measured at the middle point. Numbers are pose landmark indexes.
JOINTS = {
    "left elbow": (11, 13, 15),
    "right elbow": (12, 14, 16),
    "left shoulder": (13, 11, 23),
    "right shoulder": (14, 12, 24),
    "left hip": (11, 23, 25),
    "right hip": (12, 24, 26),
    "left knee": (23, 25, 27),
    "right knee": (24, 26, 28),
}


def ensure_models():
    for path, url in MODELS.items():
        if path.exists():
            continue
        print(f"Downloading {path.name} (first run only)...")
        partial = path.with_suffix(".part")
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    partial.write_bytes(response.read())
                partial.replace(path)
                break
            except (OSError, HTTPException) as error:
                partial.unlink(missing_ok=True)
                if attempt == 3:
                    sys.exit(f"Could not download the model: {error}")
                time.sleep(attempt)


def is_visible(point):
    return point.visibility is None or point.visibility >= MIN_VISIBILITY


def joint_angle(a, b, c):
    """Angle in degrees at b, from 3D points."""
    u = (a.x - b.x, a.y - b.y, a.z - b.z)
    v = (c.x - b.x, c.y - b.y, c.z - b.z)
    lengths = math.hypot(*u) * math.hypot(*v)
    if lengths == 0:
        return None
    cosine = sum(p * q for p, q in zip(u, v)) / lengths
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def draw_points(frame, points, lines, color, radius, check_visibility=False):
    """Draw lines between points, with a dot at both ends of each line."""
    if not points:
        return
    height, width = frame.shape[:2]
    dots = set()
    for line in lines:
        ends = points[line.start], points[line.end]
        if check_visibility and not all(map(is_visible, ends)):
            continue
        a, b = ((int(p.x * width), int(p.y * height)) for p in ends)
        cv2.line(frame, a, b, color, 2, cv2.LINE_AA)
        dots.update((a, b))
    for dot in dots:
        cv2.circle(frame, dot, radius, color, -1, cv2.LINE_AA)


def draw_text(frame, text, position, scale=0.6):
    for color, thickness in ((BLACK, 4), (WHITE, 1)):
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, thickness, cv2.LINE_AA)


def render(frame, pose, world, hands, fps, status, mirror, show_face, show_angles):
    """Return the picture to display, with the tracking drawn on it."""
    view = frame.copy()
    if show_face:
        draw_points(view, pose, FACE_LINES, GREEN, 2, True)
    draw_points(view, pose, POSE_LINES, GREEN, 5, True)
    draw_points(view, hands.get("left"), HAND_LINES, ORANGE, 4)
    draw_points(view, hands.get("right"), HAND_LINES, BLUE, 4)

    # Flip before writing any text, so the text stays readable.
    if mirror:
        view = cv2.flip(view, 1)

    if show_angles and pose and world:
        height, width = view.shape[:2]
        for a, b, c in JOINTS.values():
            if not all(is_visible(pose[i]) for i in (a, b, c)):
                continue
            angle = joint_angle(world[a], world[b], world[c])
            if angle is not None:
                x = 1 - pose[b].x if mirror else pose[b].x
                draw_text(view, f"{angle:.0f} deg",
                          (int(x * width) + 10, int(pose[b].y * height)), 0.5)

    draw_text(view, f"{fps:.0f} FPS", (12, 28))
    draw_text(view, f"Gestures: {status}", (12, 54))
    return view


def write_csv_rows(writer, frame_number, timestamp_ms, pose, hands):
    parts = {"pose": pose, "left_hand": hands.get("left"),
             "right_hand": hands.get("right")}
    names = {"pose": vision.PoseLandmark}
    for part, points in parts.items():
        for i, p in enumerate(points or []):
            name = names.get(part, HandLandmark)(i).name.lower()
            # Hands have no visibility score.
            visibility = p.visibility if part == "pose" else None
            writer.writerow([frame_number, timestamp_ms, part, i, name,
                             p.x, p.y, p.z,
                             "" if visibility is None else visibility])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Track your body and control windows with your hands.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0,
                        help="webcam number (default 0)")
    source.add_argument("--video", type=Path, help="video file to track instead")
    parser.add_argument("--csv", type=Path, help="save all points to this file")
    parser.add_argument("--no-mirror", action="store_true",
                        help="do not mirror the webcam picture")
    parser.add_argument("--no-control", action="store_true",
                        help="do not let gestures control the mouse or windows")
    return parser.parse_args()


def open_source(args):
    if args.video:
        capture = cv2.VideoCapture(str(args.video))
        problem = f"Could not open the video {args.video}"
    else:
        # Media Foundation gives a higher frame rate than DirectShow on Windows.
        backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(args.camera, backend)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        problem = (f"Could not open camera {args.camera}. Close other apps using "
                   "it, check Windows camera privacy settings, or try --camera 1")
    if not capture.isOpened():
        sys.exit(problem)
    return capture


class LatestFrame:
    """Reads the webcam in the background and always hands out the newest
    picture, so that old ones never queue up and cause a delay."""

    def __init__(self, capture):
        self._capture = capture
        self._latest = None
        self._ready = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            latest = self._capture.read()
            with self._ready:
                self._latest = latest
                self._ready.notify()
            if not latest[0]:
                return

    def read(self):
        with self._ready:
            if not self._ready.wait_for(lambda: self._latest is not None, 10):
                return False, None
            latest, self._latest = self._latest, None
        return latest

    def stop(self):
        self._running = False
        self._thread.join(timeout=2)


def create_trackers():
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    return pose, hand


def track(args, source, video_fps, pose_tracker, hand_tracker, writer, gestures,
          pointer):
    mirror = not args.video and not args.no_mirror
    show_face = show_angles = True
    control = gestures is not None
    # Live, the body is tracked on every second frame to keep up with the
    # camera. Videos and CSV recordings get every frame.
    pose_every = 1 if args.video or writer else 2
    pose, world = [], []
    start = previous = time.perf_counter()
    last_timestamp, frame_number, fps = -1, 0, 0.0

    while True:
        ok, frame = source.read()
        if not ok:
            if not args.video:
                print("The camera is not sending pictures. Is another program, or "
                      "another copy of this one, using it?", file=sys.stderr)
            elif frame_number == 0:
                print("No frames could be read from the video.", file=sys.stderr)
            return

        if args.video:
            timestamp = int(frame_number * 1000 / video_fps)
        else:
            timestamp = int((time.perf_counter() - start) * 1000)
        # The trackers require timestamps that always increase.
        timestamp = last_timestamp = max(timestamp, last_timestamp + 1)

        # Track the unmirrored picture, so left and right are really yours.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hand_result = hand_tracker.detect_for_video(image, timestamp)
        hands = {side[0].category_name.lower(): points for side, points
                 in zip(hand_result.handedness, hand_result.hand_landmarks)}

        # Move the pointer before anything else, to keep the delay short.
        now = time.perf_counter()
        status = "off"
        if control:
            gestures.update(hands, frame.shape[1] / frame.shape[0], now)
            pointer.update(gestures.state, gestures.position)
            status = gestures.state
            if status == window_control.IDLE:
                status = ("open your palm to the camera" if hands
                          else "no hand in view, raise it higher")

        if frame_number % pose_every == 0:
            result = pose_tracker.detect_for_video(image, timestamp)
            pose = result.pose_landmarks[0] if result.pose_landmarks else []
            world = result.pose_world_landmarks[0] if pose else []
        if writer:
            write_csv_rows(writer, frame_number, timestamp, pose, hands)

        now = time.perf_counter()
        current = 1 / max(now - previous, 1e-6)
        fps = current if frame_number == 0 else 0.9 * fps + 0.1 * current
        previous = now
        frame_number += 1

        cv2.imshow(WINDOW, render(frame, pose, world, hands, fps, status, mirror,
                                  show_face, show_angles))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return
        if key == ord("f"):
            show_face = not show_face
        if key == ord("a"):
            show_angles = not show_angles
        if key == ord("g") and gestures:
            control = not control
            gestures.release()
            pointer.update(gestures.state, gestures.position)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return


def main():
    args = parse_args()
    ensure_models()
    use_gestures = sys.platform == "win32" and not args.video and not args.no_control
    if sys.platform == "win32":
        window_control.use_real_pixels()
    capture = open_source(args)
    csv_file = writer = gestures = pointer = None
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    source = capture if args.video else LatestFrame(capture)
    trackers = ()
    try:
        if args.csv:
            csv_file = args.csv.open("w", newline="", encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow(["frame", "time_ms", "part", "point", "name",
                             "x", "y", "z", "visibility"])
        trackers = create_trackers()
        if use_gestures:
            gestures = window_control.GestureController(window_control.Windows())
            pointer = window_control.Pointer()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 800, 450)
        track(args, source, video_fps, *trackers, writer, gestures, pointer)
    except KeyboardInterrupt:
        pass
    finally:
        if source is not capture:
            source.stop()
        for tracker in trackers:
            tracker.close()
        capture.release()
        if pointer:
            pointer.close()
        cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
