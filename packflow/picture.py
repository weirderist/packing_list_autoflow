"""A picture of the program's own window, for the Report button. Nobody sees that it is made."""
from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes

TITLE, CLASS = "Packing List Autoflow", "Chrome_WidgetWin_1"        # Chrome and Edge show the page in a window of its own
LONG_SIDE, QUALITY = 1600, 65
log = logging.getLogger("packflow")


class _Header(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG), ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
                ("image", wintypes.DWORD), ("x", wintypes.LONG), ("y", wintypes.LONG), ("used", wintypes.DWORD), ("important", wintypes.DWORD)]


def window_picture() -> bytes:
    """A JPEG of the window, or nothing when it cannot be had. Never a picture of anything else: only a window with our title is taken."""
    try:
        return _taken()
    except Exception as error:
        log.info("no picture of the window: %s", type(error).__name__)
        return b""


def _libraries():
    user, gdi, handle = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32"), ctypes.c_void_p
    for library, name, result, takes in (
            (user, "GetForegroundWindow", handle, []), (user, "GetWindowTextW", ctypes.c_int, [handle, wintypes.LPWSTR, ctypes.c_int]), (user, "GetClassNameW", ctypes.c_int, [handle, wintypes.LPWSTR, ctypes.c_int]),
            (user, "GetWindowRect", wintypes.BOOL, [handle, ctypes.POINTER(wintypes.RECT)]), (user, "GetDC", handle, [handle]), (user, "ReleaseDC", ctypes.c_int, [handle, handle]),
            (user, "PrintWindow", wintypes.BOOL, [handle, handle, wintypes.UINT]), (gdi, "CreateCompatibleDC", handle, [handle]), (gdi, "CreateCompatibleBitmap", handle, [handle, ctypes.c_int, ctypes.c_int]),
            (gdi, "SelectObject", handle, [handle, handle]), (gdi, "DeleteObject", wintypes.BOOL, [handle]), (gdi, "DeleteDC", wintypes.BOOL, [handle]),
            (gdi, "BitBlt", wintypes.BOOL, [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, handle, ctypes.c_int, ctypes.c_int, wintypes.DWORD]),
            (gdi, "GetDIBits", ctypes.c_int, [handle, handle, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT])):
        function = getattr(library, name)
        function.restype, function.argtypes = result, takes
    return user, gdi


def _ours(user, window) -> bool:
    title, kind = ctypes.create_unicode_buffer(200), ctypes.create_unicode_buffer(100)
    user.GetWindowTextW(window, title, 200)
    user.GetClassNameW(window, kind, 100)
    return title.value == TITLE and kind.value == CLASS


def _taken(window: int = 0) -> bytes:
    """`window`: for tests. Else the one in front: the person has just clicked in it."""
    import cv2
    import numpy as np
    user, gdi = _libraries()
    aware = getattr(user, "SetThreadDpiAwarenessContext", None)     # Windows 10: true pixels also where the screen is scaled
    before = None
    if aware:
        aware.restype, aware.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        before = aware(ctypes.c_void_p(-4)) or aware(ctypes.c_void_p(-3))
    try:
        window = window or user.GetForegroundWindow()
        if not window or not _ours(user, window):
            return b""
        rect = wintypes.RECT()
        user.GetWindowRect(window, ctypes.byref(rect))
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if not 100 <= width <= 10000 or not 100 <= height <= 10000:
            return b""
        screen = user.GetDC(None)
        memory = gdi.CreateCompatibleDC(screen)
        bitmap = gdi.CreateCompatibleBitmap(screen, width, height)
        old = gdi.SelectObject(memory, bitmap)
        try:
            header = _Header(ctypes.sizeof(_Header), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
            pixels = np.empty((height, width, 4), np.uint8)
            for take in (lambda: user.PrintWindow(window, memory, 2), lambda: gdi.BitBlt(memory, 0, 0, width, height, screen, rect.left, rect.top, 0x00CC0020)):       # Windows 7 only knows the second
                if take() and gdi.GetDIBits(memory, bitmap, 0, height, pixels.ctypes.data, ctypes.byref(header), 0) and pixels[..., :3].std() > 4:
                    break
            else:
                return b""
        finally:
            gdi.SelectObject(memory, old)
            gdi.DeleteObject(bitmap)
            gdi.DeleteDC(memory)
            user.ReleaseDC(None, screen)
        image, scale = pixels[..., :3], LONG_SIDE / max(width, height)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        good, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        return data.tobytes() if good else b""
    finally:
        if before:
            aware(ctypes.c_void_p(before))
