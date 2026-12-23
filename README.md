# Body Tracker

Control your Windows PC with your hand, using only a webcam. Point to move the
mouse, pinch to click, tilt a finger to scroll, and make a fist to minimize a
window. It also draws your body, hands and a simple face live, with the angles
of your main joints.

Built with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) and
OpenCV.

## Setup

You need a webcam and Python 3. It was made and tested on Windows 11 with
Python 3.13. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe body_tracker.py
```

The first run downloads two tracking models (about 14 MB in total) from Google.

## Gestures

Hold an **open palm** up to the camera first. A ring appears around the mouse
pointer when your hand is in control.

| Gesture | Action | Ring |
|---|---|---|
| Move your hand | Move the pointer | Green |
| Quick pinch (thumb and index finger) | Click; pinch twice quickly to double-click | Blue |
| Pinch and move | Drag the window under the pointer | Yellow |
| Point only your index finger, then tilt it up or down | Scroll; point it at the camera to stop | Purple |
| Hold a closed fist | Minimize the window under the pointer | Orange |

Clicks are real, so try it over something harmless first. Lower your hand to let
go of the mouse.

## Keys

Click the tracker window first.

| Key | Action |
|---|---|
| `Q` or `Esc` | Quit |
| `G` | Turn gestures on or off |
| `F` | Show or hide the face |
| `A` | Show or hide joint angles |

## Options

| Option | What it does |
|---|---|
| `--camera 1` | Use another webcam |
| `--video clip.mp4` | Track a video file, without gestures |
| `--csv out.csv` | Save every tracked point to a CSV file |
| `--no-control` | Track only, without controlling the mouse |
| `--no-mirror` | Do not mirror the webcam picture |

## Tuning

The settings are at the top of `window_control.py`:

- `STEADY` and `QUICK`: pointer smoothing. Higher means less delay but more shaking.
- `PINCH_ON` and `PINCH_OFF`: how close your fingers must be to pinch and let go.
- `SCROLL_UP` and `SCROLL_DOWN`: how far to tilt your finger before it scrolls.
- `SCROLL_MIN` and `SCROLL_MAX`: scrolling speed.
- `FIST_SECONDS`: how long to hold a fist to minimize a window.

## Troubleshooting

- **No ring appears:** read the `Gestures:` line in the tracker window. It says
  whether the camera can see your hand.
- **The camera does not open or sends no pictures:** close other programs that use
  it, including other copies of this one, or try `--camera 1`.
- **A pinch acts like a fist:** keep your other fingers up while pinching.
- **Some windows do not respond:** Windows normally stops ordinary programs from
  controlling apps that run as administrator.

## Limits

- Gestures work on Windows only.
- One hand controls the mouse at a time, and one person's body is tracked.
- There is no right-click, and no dragging of things inside a window.

## Privacy

All tracking happens on your computer. Webcam pictures are never saved or
uploaded. Points are saved only if you use `--csv`.
