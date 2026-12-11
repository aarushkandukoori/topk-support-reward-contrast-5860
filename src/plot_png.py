"""Minimal grayscale PNG plotting with the Python standard library only.

Used by run_demo.py when matplotlib is not installed, so the demo always
writes results/figure.png. Supports lines (solid or dashed), hollow markers,
and upper-case text from a built-in 5x7 bitmap font.
"""
import math
import struct
import zlib

_FONT_SRC = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
}
FONT = {ch: [int(row, 2) for row in rows.split()]
        for ch, rows in _FONT_SRC.items()}

# matplotlib-style line style -> on/off dash lengths in pixels (None = solid)
DASHES = {"-": None, "--": (10, 6), "-.": (10, 4, 2, 4), ":": (2, 4)}


def text_width(s, scale=1):
    """Pixel width of a string in the built-in font."""
    return max(0, 6 * scale * len(s) - scale)


def _dash_on(pos, dash, period):
    """Whether arc length pos falls in an 'on' part of the dash pattern."""
    pos %= period
    on = True
    for length in dash:
        if pos < length:
            return on
        pos -= length
        on = not on
    return on


class Canvas:
    """White 8-bit grayscale canvas. Drawing keeps the darker pixel."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray(b"\xff" * (width * height))

    def dot(self, x, y, g):
        x = int(round(x))
        y = int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            i = y * self.w + x
            if g < self.px[i]:
                self.px[i] = g

    def stamp(self, x, y, g, width):
        if width <= 1:
            self.dot(x, y, g)
            return
        lo = -(width // 2)
        hi = width - width // 2
        for dy in range(lo, hi):
            for dx in range(lo, hi):
                self.dot(x + dx, y + dy, g)

    def polyline(self, pts, g, width=1, dash=None):
        period = sum(dash) if dash else 0
        dist = 0.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            n = max(1, int(math.ceil(seg * 2)))
            for t in range(n + 1):
                f = t / n
                if dash and not _dash_on(dist + seg * f, dash, period):
                    continue
                self.stamp(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, g, width)
            dist += seg

    def marker(self, x, y, kind, g, r=4):
        if kind == "x":
            self.polyline([(x - r, y - r), (x + r, y + r)], g, 2)
            self.polyline([(x - r, y + r), (x + r, y - r)], g, 2)
            return
        if kind == "o":
            pts = [(x + r * math.cos(t * math.pi / 12),
                    y + r * math.sin(t * math.pi / 12)) for t in range(25)]
        elif kind == "s":
            pts = [(x - r, y - r), (x + r, y - r), (x + r, y + r),
                   (x - r, y + r), (x - r, y - r)]
        elif kind == "^":
            pts = [(x, y - r - 1), (x + r + 1, y + r), (x - r - 1, y + r),
                   (x, y - r - 1)]
        else:  # "D" diamond
            pts = [(x, y - r - 1), (x + r + 1, y), (x, y + r + 1),
                   (x - r - 1, y), (x, y - r - 1)]
        self.polyline(pts, g, 2)

    def text(self, x, y, s, g=0, scale=1, anchor="left"):
        s = s.upper()
        w = text_width(s, scale)
        if anchor == "center":
            x -= w / 2.0
        elif anchor == "right":
            x -= w
        x = int(round(x))
        y = int(round(y))
        for ch in s:
            rows = FONT.get(ch, FONT[" "])
            for ry, bits in enumerate(rows):
                for rx in range(5):
                    if (bits >> (4 - rx)) & 1:
                        for sy in range(scale):
                            for sx in range(scale):
                                self.dot(x + rx * scale + sx,
                                         y + ry * scale + sy, g)
            x += 6 * scale

    def save_png(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type: none
            raw += self.px[y * self.w:(y + 1) * self.w]

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            f.write(chunk(b"IHDR", ihdr))
            f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
            f.write(chunk(b"IEND", b""))


class Axes:
    """A rectangular plot area on a Canvas with linear x and y scales."""

    def __init__(self, canvas, left, top, right, bottom, xlim, ylim):
        self.c = canvas
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
        self.xlim = xlim
        self.ylim = ylim

    def x(self, v):
        x0, x1 = self.xlim
        return self.left + (v - x0) / (x1 - x0) * (self.right - self.left)

    def y(self, v):
        y0, y1 = self.ylim
        return self.bottom - (v - y0) / (y1 - y0) * (self.bottom - self.top)

    def grid(self, xticks, yticks, gray=220):
        c = self.c
        for v in xticks:
            px = self.x(v)
            c.polyline([(px, self.top), (px, self.bottom)], gray)
            c.polyline([(px, self.bottom), (px, self.bottom + 4)], 0)
            c.text(px, self.bottom + 8, f"{v:.1f}", anchor="center")
        for v in yticks:
            py = self.y(v)
            c.polyline([(self.left, py), (self.right, py)], gray)
            c.polyline([(self.left - 4, py), (self.left, py)], 0)
            c.text(self.left - 7, py - 3, f"{v:.1f}", anchor="right")

    def box(self):
        l, t, r, b = self.left, self.top, self.right, self.bottom
        self.c.polyline([(l, t), (r, t), (r, b), (l, b), (l, t)], 0)

    def plot(self, xs, ys, g, width=2, dash=None):
        pts = [(self.x(a), self.y(b)) for a, b in zip(xs, ys)]
        self.c.polyline(pts, g, width, dash)

    def markers(self, xs, ys, kind, g):
        for a, b in zip(xs, ys):
            self.c.marker(self.x(a), self.y(b), kind, g)
