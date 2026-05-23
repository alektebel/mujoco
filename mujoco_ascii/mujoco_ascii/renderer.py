from __future__ import annotations
import contextlib, signal
from typing import Iterator, Optional
import numpy as np
from .converters import RenderMode, convert
from .display import FramePacer, hide_cursor, print_frame, show_cursor, terminal_size

class MujocoAsciiRenderer:
    def __init__(self, model, data, *, mode="half_block", cols=None, rows=None,
                 camera_id=-1, render_w=320, render_h=240):
        import mujoco
        self._model, self._data = model, data
        self._mode, self._cols, self._rows = mode, cols, rows
        self._camera_id = camera_id
        self._mj_renderer = mujoco.Renderer(model, height=render_h, width=render_w)
        self._mj = mujoco

    @property
    def mode(self): return self._mode
    @mode.setter
    def mode(self, v): self._mode = v

    def _effective_size(self):
        tc, tr = terminal_size()
        return (self._cols or tc), (self._rows or max(1, tr-1))

    def capture(self):
        self._mj_renderer.update_scene(self._data, camera=self._camera_id)
        return self._mj_renderer.render()

    def render(self):
        frame = self.capture()
        cols, rows = self._effective_size()
        return convert(frame, cols, rows, self._mode)

    def display(self, *, first_frame=False):
        print_frame(self.render(), first_frame=first_frame)

    def live(self, step_fn, *, fps=20.0, max_steps=None):
        pacer, first, step = FramePacer(fps), True, 0
        hide_cursor()
        def _sigint(s, f): raise KeyboardInterrupt
        old = signal.signal(signal.SIGINT, _sigint)
        try:
            while max_steps is None or step < max_steps:
                step_fn(); self.display(first_frame=first); first=False; pacer.wait(); step+=1
        except KeyboardInterrupt: pass
        finally:
            signal.signal(signal.SIGINT, old); show_cursor(); print()

    def close(self): self._mj_renderer.close()
    def __enter__(self): return self
    def __exit__(self, *_): self.close()

@contextlib.contextmanager
def from_xml(xml_path, *, mode="half_block", **kwargs):
    import mujoco
    model = mujoco.MjModel.from_xml_path(xml_path)
    data  = mujoco.MjData(model)
    r     = MujocoAsciiRenderer(model, data, mode=mode, **kwargs)
    try:    yield r, model, data
    finally: r.close()
