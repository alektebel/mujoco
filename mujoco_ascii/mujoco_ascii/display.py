from __future__ import annotations
import shutil, sys, time

def terminal_size():
    ts = shutil.get_terminal_size(fallback=(80,24))
    return ts.columns, ts.lines

def hide_cursor(): sys.stdout.write("\033[?25l"); sys.stdout.flush()
def show_cursor(): sys.stdout.write("\033[?25h"); sys.stdout.flush()
def move_to_top(): sys.stdout.write("\033[H")
def clear_screen(): sys.stdout.write("\033[2J\033[H"); sys.stdout.flush()

def print_frame(s, *, first_frame=False):
    if first_frame: clear_screen()
    else:           move_to_top()
    sys.stdout.write(s)
    sys.stdout.write("\033[0m")
    sys.stdout.flush()

class FramePacer:
    def __init__(self, fps):
        self._period = 1.0 / max(fps, 0.1)
        self._last   = time.perf_counter()
    def wait(self):
        now = time.perf_counter()
        rem = self._period - (now - self._last)
        if rem > 0: time.sleep(rem)
        self._last = time.perf_counter()
