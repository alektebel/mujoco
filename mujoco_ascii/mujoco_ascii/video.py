from __future__ import annotations
import re
from pathlib import Path
import numpy as np

_SGR_RE = re.compile(r"\033\[([^m]*)m")

def _parse_half_block_line(line, n_cols):
    pairs, fg, bg, i = [], (200,200,200), (0,0,0), 0
    while i < len(line) and len(pairs) < n_cols:
        if line[i] == "\033":
            m = _SGR_RE.match(line, i)
            if m:
                p = m.group(1).split(";")
                if len(p)>=5 and p[0]=="38" and p[1]=="2": fg=(int(p[2]),int(p[3]),int(p[4]))
                elif len(p)>=5 and p[0]=="48" and p[1]=="2": bg=(int(p[2]),int(p[3]),int(p[4]))
                elif m.group(1) in ("0",""): fg,bg=(200,200,200),(0,0,0)
                i = m.end()
            else: i+=1
        elif line[i]=="▄": pairs.append((fg,bg)); i+=1
        else: i+=1
    while len(pairs)<n_cols: pairs.append(((0,0,0),(0,0,0)))
    return pairs

def _count_block_chars(line): return sum(1 for ch in line if ch=="▄")

def half_block_to_array(ansi_str, cell_w=8, cell_h=16, scale=1):
    lines = [l for l in ansi_str.split("\n") if l]
    n_rows = len(lines)
    n_cols = max((_count_block_chars(l) for l in lines), default=1)
    cw, ch = cell_w*scale, cell_h*scale
    half   = ch//2
    fg_all = np.zeros((n_rows,n_cols,3),dtype=np.uint8)
    bg_all = np.zeros((n_rows,n_cols,3),dtype=np.uint8)
    for r,line in enumerate(lines):
        for c,(fg,bg) in enumerate(_parse_half_block_line(line,n_cols)):
            fg_all[r,c]=fg; bg_all[r,c]=bg
    fg_px = np.repeat(fg_all,cw,axis=1)
    bg_px = np.repeat(bg_all,cw,axis=1)
    top   = np.repeat(bg_px[:,np.newaxis,:,:],half,axis=1)
    bot   = np.repeat(fg_px[:,np.newaxis,:,:],half,axis=1)
    return np.concatenate([top,bot],axis=1).reshape(n_rows*ch, n_cols*cw, 3)

class VideoRecorder:
    def __init__(self, renderer, output_path, *, fps=20.0, cols=60, rows=20,
                 cell_w=8, cell_h=16, scale=2):
        self._renderer, self._output_path = renderer, Path(output_path)
        self._fps, self._cols, self._rows = fps, cols, rows
        self._cell_w, self._cell_h, self._scale = cell_w, cell_h, scale
        self._frames = []
        renderer._cols, renderer._rows = cols, rows

    def capture(self):
        ansi_str = self._renderer.render()
        self._frames.append(half_block_to_array(ansi_str, self._cell_w, self._cell_h, self._scale))

    def save(self):
        sfx = self._output_path.suffix.lower()
        if sfx == ".gif": return self._save_gif()
        raise ValueError(f"Use .gif (mp4 needs imageio[ffmpeg])")

    def _save_gif(self):
        from PIL import Image
        pil = [Image.fromarray(f) for f in self._frames]
        q   = [f.quantize(method=Image.Quantize.MEDIANCUT) for f in pil]
        q[0].save(self._output_path, save_all=True, append_images=q[1:],
                  duration=int(1000/self._fps), loop=0, optimize=True)
        print(f"Saved {len(self._frames)} frames → {self._output_path}  ({self._output_path.stat().st_size//1024} KB)")
        return self._output_path

    @property
    def frame_count(self): return len(self._frames)
