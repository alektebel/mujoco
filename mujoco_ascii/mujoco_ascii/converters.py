from __future__ import annotations
import base64, zlib
from typing import Literal
import numpy as np

_ASCII_RAMP = " .`':;-_^=+/|\\<>()rjftLJCUYXZO0Qoahkbdpqwm*WMB8&%$#@█"
_BRAILLE_DOTS = [(0,0,0x01),(0,1,0x02),(0,2,0x04),(1,0,0x08),(1,1,0x10),(1,2,0x20),(0,3,0x40),(1,3,0x80)]

def _resize_nearest(frame, new_h, new_w):
    h, w = frame.shape[:2]
    ri = np.round(np.linspace(0, h-1, new_h)).astype(int)
    ci = np.round(np.linspace(0, w-1, new_w)).astype(int)
    return frame[np.ix_(ri, ci)]

def _rgb_to_gray(rgb):
    return (0.2126*rgb[...,0] + 0.7152*rgb[...,1] + 0.0722*rgb[...,2]).astype(np.uint8)

def to_ascii(frame, cols, rows, *, color=False):
    small = _resize_nearest(frame, rows, cols)
    gray  = _rgb_to_gray(small)
    n     = len(_ASCII_RAMP) - 1
    idx   = (gray.astype(np.float32)/255.0*n).astype(int).clip(0,n)
    lines = []
    if color:
        for r in range(rows):
            parts = []
            for c in range(cols):
                rr,gg,bb = small[r,c]
                parts.append(f"\033[38;2;{rr};{gg};{bb}m{_ASCII_RAMP[idx[r,c]]}")
            lines.append("".join(parts) + "\033[0m")
    else:
        for r in range(rows):
            lines.append("".join(_ASCII_RAMP[idx[r,c]] for c in range(cols)))
    return "\n".join(lines)

def to_half_block(frame, cols, rows):
    small = _resize_nearest(frame, rows*2, cols)
    lines = []
    for row in range(rows):
        top, bot = small[row*2], small[row*2+1]
        parts = []
        for c in range(cols):
            tr,tg,tb = int(top[c,0]),int(top[c,1]),int(top[c,2])
            br,bg,bb = int(bot[c,0]),int(bot[c,1]),int(bot[c,2])
            parts.append(f"\033[38;2;{br};{bg};{bb}m\033[48;2;{tr};{tg};{tb}m▄")
        lines.append("".join(parts) + "\033[0m")
    return "\n".join(lines)

def to_braille(frame, cols, rows, *, threshold=100, invert=False, color=False):
    small  = _resize_nearest(frame, rows*4, cols*2)
    binary = (_rgb_to_gray(small) > threshold) ^ invert
    lines  = []
    for cr in range(rows):
        parts = []
        for cc in range(cols):
            code = 0x2800
            for pc,pr,bit in _BRAILLE_DOTS:
                if binary[cr*4+pr, cc*2+pc]: code |= bit
            if color:
                avg = small[cr*4:cr*4+4, cc*2:cc*2+2].mean(axis=(0,1)).astype(int)
                parts.append(f"\033[38;2;{int(avg[0])};{int(avg[1])};{int(avg[2])}m{chr(code)}")
            else:
                parts.append(chr(code))
        lines.append("".join(parts) + ("\033[0m" if color else ""))
    return "\n".join(lines)

def to_kitty(frame, cols, rows):
    import struct
    h2,w2 = frame.shape[:2]
    raw = bytearray()
    for r in range(h2):
        raw.append(0); raw.extend(frame[r].tobytes())
    comp = zlib.compress(bytes(raw), 6)
    def chunk(tag, data):
        crc = struct.pack(">I", zlib.crc32(tag+data)&0xFFFFFFFF)
        return struct.pack(">I",len(data))+tag+data+crc
    ihdr = struct.pack(">IIBBBBB",w2,h2,8,2,0,0,0)
    png  = b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",ihdr)+chunk(b"IDAT",comp)+chunk(b"IEND",b"")
    b64  = base64.standard_b64encode(png).decode()
    parts = []
    for i,ck in enumerate([b64[j:j+4096] for j in range(0,len(b64),4096)]):
        more = 0 if i == len(b64)//4096 else 1
        ctrl = (f"a=T,f=100,c={cols},r={rows},m={more}" if i==0 else f"m={more}")
        parts.append(f"\033_G{ctrl};{ck}\033\\")
    parts.append(f"\033[{rows}B")
    return "".join(parts)

RenderMode = Literal["ascii","ascii_color","half_block","braille","braille_color","kitty"]
_DISPATCH = {
    "ascii":         lambda f,c,r: to_ascii(f,c,r,color=False),
    "ascii_color":   lambda f,c,r: to_ascii(f,c,r,color=True),
    "half_block":    to_half_block,
    "braille":       lambda f,c,r: to_braille(f,c,r,color=False),
    "braille_color": lambda f,c,r: to_braille(f,c,r,color=True),
    "kitty":         to_kitty,
}

def convert(frame, cols, rows, mode):
    fn = _DISPATCH.get(mode)
    if fn is None: raise ValueError(f"Unknown mode {mode!r}")
    return fn(frame, cols, rows)
