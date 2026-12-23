"""Hand gestures that work as a mouse and move windows (Windows only).

    Open palm, held briefly     take control; the mouse pointer follows you
    Quick pinch (thumb, index)  click; pinch twice quickly to double-click
    Pinch and move              drag the window under the pointer, let go to drop
    Point with only the index   scroll: tilt the finger up or down, and point it
    finger                      forward to stop
    Closed fist, held briefly   minimize the window under the pointer
"""

import ctypes
import math
import sys
import tkinter as tk
from collections import deque
from ctypes import wintypes

ARM_SECONDS = 0.3      # open palm needed before a hand controls anything
FIST_SECONDS = 0.6     # fist needed to minimize
LOST_SECONDS = 0.4     # how long a hand may vanish before it loses control
PINCH_ON, PINCH_OFF = 0.28, 0.45  # thumb-index gap, relative to palm size

DRAG_PIXELS = 45       # moving this far while pinching drags the window
AIM_SECONDS = 0.1      # click where you pointed just before the pinch began
DOUBLE_SECONDS, DOUBLE_PIXELS = 0.5, 50  # second click snaps to the first

# Scrolling. Tilt is 1 for a finger pointing straight up, 0 for straight at the
# camera and -1 for straight down. Between the two limits nothing scrolls.
SCROLL_UP, SCROLL_DOWN = 0.5, -0.35
SCROLL_MIN, SCROLL_MAX = 2, 14  # wheel notches per second, by how far it tilts
SCROLL_FRAMES = 3      # pictures in a row needed to start or stop scrolling

# Smoothing: a higher STEADY means less delay but more shaking when still, and
# a higher QUICK means less delay while moving.
STEADY, QUICK = 1.5, 0.015

# Part of the camera picture that maps to the whole screen, so that you can
# reach the screen edges without your hand leaving the picture.
LEFT, RIGHT, TOP, BOTTOM = 0.2, 0.8, 0.15, 0.7

IDLE, POINTING, PINCHED = "idle", "pointing", "pinch"
HOLDING, FIST, SCROLLING = "moving window", "fist", "scroll"


def finger_angle(points, aspect, knuckle):
    """Bend of a finger at its middle joint: 180 is straight. Uses depth, so it
    also works for a finger that points at the camera."""
    base, joint, tip = (
        (points[i].x * aspect, points[i].y, points[i].z * aspect)
        for i in (knuckle, knuckle + 1, knuckle + 3))
    u = [a - b for a, b in zip(base, joint)]
    v = [a - b for a, b in zip(tip, joint)]
    lengths = max(math.hypot(*u) * math.hypot(*v), 1e-9)
    cosine = sum(a * b for a, b in zip(u, v)) / lengths
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def scroll_tilt(points, aspect):
    """How far the index finger tilts up (1) or down (-1), or None unless only
    the index finger is stretched out."""
    if finger_angle(points, aspect, 5) < 140:
        return None
    if any(finger_angle(points, aspect, i) > 120 for i in (9, 13, 17)):
        return None
    base, tip = points[5], points[8]
    length = math.hypot((tip.x - base.x) * aspect, tip.y - base.y,
                        (tip.z - base.z) * aspect)
    return (base.y - tip.y) / max(length, 1e-6)


def hand_shape(points, aspect):
    """Return (pinch gap, is open palm, is fist) for one hand."""
    def distance(a, b):
        return math.hypot((points[a].x - points[b].x) * aspect,
                          points[a].y - points[b].y)

    palm = max(distance(0, 9), 1e-6)
    # A finger is straight when its tip is further from the wrist than its
    # middle joint is.
    straight = [distance(tip, 0) > distance(tip - 2, 0) for tip in (8, 12, 16, 20)]
    upright = points[0].y > points[9].y
    gap = distance(4, 8) / palm
    is_open = all(straight) and upright and gap > PINCH_OFF
    # A finger pointing at the camera looks short, but it is not a fist.
    is_fist = not any(straight) and finger_angle(points, aspect, 5) < 140
    return gap, is_open, is_fist


class Smoother:
    """One Euro filter: steady when the hand is still, quick when it moves."""

    def __init__(self, value, now):
        self.value, self.time, self.speed = value, now, 0.0

    @staticmethod
    def _weight(cutoff, elapsed):
        return 1 / (1 + 1 / (2 * math.pi * cutoff * elapsed))

    def update(self, value, now):
        elapsed = max(now - self.time, 1e-3)
        self.time = now
        speed = math.dist(value, self.value) / elapsed
        self.speed += (speed - self.speed) * self._weight(3.0, elapsed)
        weight = self._weight(STEADY + QUICK * self.speed, elapsed)
        self.value = tuple(old + (new - old) * weight
                           for old, new in zip(self.value, value))
        return self.value


class GestureController:
    """Turns hand positions into window actions, one hand at a time."""

    def __init__(self, windows):
        self.windows = windows
        self.state = IDLE
        self.position = None
        self._open_since = {}
        self._last_click = None
        self._reset()

    def _reset(self):
        self.state, self.position, self._hand = IDLE, None, None
        self._window = self._offset = self._target = self._smoother = None
        self._trail = deque()
        self._scroll_count = 0
        self._scroll_rest = 0.0
        self._last_seen = self._fist_since = 0.0
        self._fist_done = False
        self._open_since.clear()

    def release(self):
        self._reset()

    def update(self, hands, aspect, now):
        """hands maps "left"/"right" to that hand's 21 points."""
        if self._hand is None:
            self._look_for_open_palm(hands, aspect, now)
            return
        points = hands.get(self._hand)
        if points is None:
            if now - self._last_seen > LOST_SECONDS:
                self._reset()
            return
        elapsed, self._last_seen = now - self._last_seen, now
        self._point(points, now)
        if self._scroll(points, aspect, elapsed):
            return
        gap, _, is_fist = hand_shape(points, aspect)

        if self.state == HOLDING:
            if gap > PINCH_OFF:
                self.state, self._window = POINTING, None
            else:
                x, y = self.position
                self.windows.move(self._window, x - self._offset[0],
                                  y - self._offset[1])
        elif is_fist:
            if self.state != FIST:
                self.state, self._fist_since = FIST, now
                self._fist_done = False
                # Remember the target now, in case the hand drifts.
                self._window = self.windows.at(*self.position)
            elif not self._fist_done and now - self._fist_since >= FIST_SECONDS:
                self._fist_done = True
                if self._window:
                    self.windows.minimize(self._window)
        elif self.state == PINCHED:
            if gap > PINCH_OFF:
                self.state = POINTING
                self._click(now)
                return
            if math.dist(self.position, self._pinch_start) > DRAG_PIXELS:
                window = self.windows.at(*self._target)
                if window:
                    self._offset = self.windows.grab(window, *self._target)
                    self._window, self.state = window, HOLDING
        elif gap < PINCH_ON:
            # Closing or opening a fist can look like a pinch for a moment, so
            # after a fist the hand has to open first.
            if self.state == POINTING:
                self.state = PINCHED
                self._pinch_start = self.position
                self._target = self._trail[0][1]
        elif gap > PINCH_OFF:
            self.state, self._window = POINTING, None

        # Hold the pointer still during a pinch, so the click lands on target.
        self.windows.point(*(self._target if self.state == PINCHED
                             else self.position))

    def _scroll(self, points, aspect, elapsed):
        """Handle the scroll gesture. True if it used this picture."""
        if self.state not in (POINTING, SCROLLING):
            return False
        tilt = scroll_tilt(points, aspect)
        scrolling = self.state == SCROLLING
        if (tilt is not None) == scrolling:
            self._scroll_count = 0
        else:
            self._scroll_count += 1
            if self._scroll_count >= SCROLL_FRAMES:
                self._scroll_count = 0
                self.state = POINTING if scrolling else SCROLLING
                # Keep the pointer where it was before the finger shape changed.
                self._target = self._trail[0][1]
                self._scroll_rest = 0.0
        if tilt is None:
            return self.state == SCROLLING
        if self.state != SCROLLING:
            return True

        if tilt > SCROLL_UP:
            amount = (tilt - SCROLL_UP) / (1 - SCROLL_UP)
            direction = 1
        elif tilt < SCROLL_DOWN:
            amount = (SCROLL_DOWN - tilt) / (1 + SCROLL_DOWN)
            direction = -1
        else:
            self._scroll_rest = 0.0
            return True
        speed = SCROLL_MIN + (SCROLL_MAX - SCROLL_MIN) * min(amount, 1)
        self._scroll_rest += direction * speed * min(elapsed, 0.1)
        # Send thirds of a notch, so that scrolling looks smooth.
        steps = int(self._scroll_rest * 3)
        if steps:
            self._scroll_rest -= steps / 3
            self.windows.point(*self._target)
            self.windows.scroll(steps / 3)
        return True

    def _click(self, now):
        target = self._target
        if self._last_click:
            when, where = self._last_click
            if (now - when < DOUBLE_SECONDS
                    and math.dist(target, where) < DOUBLE_PIXELS):
                target = where
        self._last_click = now, target
        self.windows.click(*target)

    def _look_for_open_palm(self, hands, aspect, now):
        for name in ("right", "left"):
            points = hands.get(name)
            if points is None or not hand_shape(points, aspect)[1]:
                self._open_since.pop(name, None)
            elif now - self._open_since.setdefault(name, now) >= ARM_SECONDS:
                self._hand, self.state, self._last_seen = name, POINTING, now
                self._point(points, now)
                return

    def _point(self, points, now):
        # The middle knuckle barely moves while pinching or making a fist.
        # x is reversed because the camera faces you.
        x = (1 - points[9].x - LEFT) / (RIGHT - LEFT)
        y = (points[9].y - TOP) / (BOTTOM - TOP)
        left, top, width, height = self.windows.screen()
        x = left + min(max(x, 0), 1) * (width - 1)
        y = top + min(max(y, 0), 1) * (height - 1)
        if self._smoother is None:
            self._smoother = Smoother((x, y), now)
        self.position = self._smoother.update((x, y), now)
        self._trail.append((now, self.position))
        while now - self._trail[0][0] > AIM_SECONDS:
            self._trail.popleft()


if sys.platform == "win32":
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.IsHungAppWindow.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [wintypes.UINT]
    user32.mouse_event.argtypes = [wintypes.DWORD] * 4 + [ctypes.c_size_t]
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]

GWL_STYLE, GWL_EXSTYLE = -16, -20
SW_MINIMIZE, SW_RESTORE = 6, 9
WS_MINIMIZEBOX = 0x20000
MOUSE_DOWN, MOUSE_UP, MOUSE_WHEEL = 0x2, 0x4, 0x800
# Layered + transparent (clicks pass through) + no taskbar button + no focus.
OVERLAY_STYLE = 0x80000 | 0x20 | 0x80 | 0x08000000
# Keep size, order and focus; do not wait for the other app.
MOVE_FLAGS = 0x1 | 0x4 | 0x10 | 0x4000
SYSTEM_WINDOWS = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


def use_real_pixels():
    """Make window positions correct on scaled displays. Call before any window."""
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


class Windows:
    """The few window operations the gestures need."""

    def screen(self):
        """Left, top, width and height of all monitors together."""
        return tuple(user32.GetSystemMetrics(i) for i in (76, 77, 78, 79))

    def at(self, x, y):
        """The app window at a screen position, or None for desktop/taskbar."""
        child = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
        window = user32.GetAncestor(child, 2) if child else None
        if not window:
            return None
        name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(window, name, 256)
        if name.value in SYSTEM_WINDOWS or user32.IsHungAppWindow(window):
            return None
        return window

    def grab(self, window, x, y):
        """Prepare a window for moving; return where in the window it is held."""
        was_maximized = user32.IsZoomed(window)
        if was_maximized:
            user32.ShowWindow(window, SW_RESTORE)
        rect = wintypes.RECT()
        user32.GetWindowRect(window, ctypes.byref(rect))
        if was_maximized:
            return (rect.right - rect.left) / 2, 20
        return x - rect.left, y - rect.top

    def move(self, window, x, y):
        user32.SetWindowPos(window, None, int(x), int(y), 0, 0, MOVE_FLAGS)

    def point(self, x, y):
        user32.SetCursorPos(int(x), int(y))

    def click(self, x, y):
        self.point(x, y)
        user32.mouse_event(MOUSE_DOWN, 0, 0, 0, 0)
        user32.mouse_event(MOUSE_UP, 0, 0, 0, 0)

    def scroll(self, notches):
        """Turn the mouse wheel; positive is up."""
        amount = round(notches * 120) & 0xFFFFFFFF
        user32.mouse_event(MOUSE_WHEEL, 0, 0, amount, 0)

    def minimize(self, window):
        if user32.GetWindowLongW(window, GWL_STYLE) & WS_MINIMIZEBOX:
            user32.ShowWindowAsync(window, SW_MINIMIZE)


class Pointer:
    """A ring around the mouse pointer that clicks pass through."""

    SIZE = 80
    COLORS = {POINTING: "#20e050", PINCHED: "#2090ff", HOLDING: "#ffd020", FIST: "#ff9030",
              SCROLLING: "#c060ff"}

    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True, "-transparentcolor", "magenta")
        self.root.geometry(f"{self.SIZE}x{self.SIZE}")
        self.canvas = tk.Canvas(self.root, bg="magenta", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        box = 8, 8, self.SIZE - 8, self.SIZE - 8
        self.canvas.create_oval(*box, outline="black", width=14)
        self.ring = self.canvas.create_oval(*box, outline="white", width=9)
        self.root.update()
        self.window = user32.GetAncestor(self.root.winfo_id(), 2)
        style = user32.GetWindowLongW(self.window, GWL_EXSTYLE)
        user32.SetWindowLongW(self.window, GWL_EXSTYLE, style | OVERLAY_STYLE)
        self.shown = False

    def update(self, state, position):
        show = state != IDLE and position is not None
        if show:
            self.canvas.itemconfigure(self.ring, outline=self.COLORS[state])
            x, y = (int(v) - self.SIZE // 2 for v in position)
            self.root.geometry(f"+{x}+{y}")
        if show != self.shown:
            self.root.deiconify() if show else self.root.withdraw()
            self.shown = show
        self.root.update()

    def close(self):
        self.root.destroy()
