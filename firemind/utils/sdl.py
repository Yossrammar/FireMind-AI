"""Two features of the SDL library that pygame 2.6 ships with but does not expose."""

import ctypes
import os

import pygame


def _library():
    try:
        return ctypes.CDLL(os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll"))
    except OSError:
        return None


def set_minimum_window_size(width: int, height: int) -> None:
    """Optional: if it fails, the layout still protects itself with its own minimum.

    (pygame._sdl2.Window is avoided on purpose: a temporary Window object leaves a
    dangling pointer inside SDL and crashes the program later.)
    """
    sdl = _library()
    if sdl is None:
        return
    sdl.SDL_GetWindowFromID.argtypes = (ctypes.c_uint32,)
    sdl.SDL_GetWindowFromID.restype = ctypes.c_void_p
    sdl.SDL_SetWindowMinimumSize.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    for window_id in range(1, 100):  # SDL numbers windows from 1; the application has only one
        window = sdl.SDL_GetWindowFromID(window_id)
        if window:
            sdl.SDL_SetWindowMinimumSize(window, width, height)
            return


def copy_to_clipboard(text: str) -> bool:
    """Return True when the text was copied."""
    sdl = _library()
    if sdl is None:
        return False
    sdl.SDL_SetClipboardText.argtypes = (ctypes.c_char_p,)
    return sdl.SDL_SetClipboardText(text.encode("utf-8")) == 0
