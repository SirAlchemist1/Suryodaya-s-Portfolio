"""
A small film engine for the launch films, after wellmade's launch-videos (motion graphics)
and product-motion-films skills:

- UI is stepped: every picture holds 2 frames at 30 fps (15 a second). Camera moves are smooth.
- Hard cuts only. Type scrambles in left to right; it never fades.
- Stickers slam in at 3x and -12 deg and settle at -3 deg in 0.5 s.
- A big cursor (about 90 px at 1080p) with a white halo, a dwell before every click.
- One font per film (Inter Tight), mono only for small machine labels.
"""
import math
import random

import cairocffi as cairo
import numpy as np
from PIL import Image

W, H, FPS = 1920, 1080, 30
SANS = 'Inter Tight'
MONO = 'IBM Plex Mono Medium'
DEVA = 'IBM Plex Sans Devanagari Medium'
BOLD = cairo.FONT_WEIGHT_BOLD
NORMAL = cairo.FONT_WEIGHT_NORMAL


def rgb(hexcode):
    h = hexcode.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def clamp(u):
    return min(1.0, max(0.0, u))


def ease_io(u):
    u = clamp(u)
    return u * u * (3 - 2 * u)


def ease_out(u):
    u = clamp(u)
    return 1 - (1 - u) ** 3


def ease_in(u):
    u = clamp(u)
    return u ** 3


def stepped(t):
    return math.floor(t * FPS / 2) * 2 / FPS


def lerp(a, b, u):
    return a + (b - a) * u


def lerp2(p, q, u):
    return (lerp(p[0], q[0], u), lerp(p[1], q[1], u))


def path(t, keys):
    """Point along [(time, (x, y))] keyframes, eased between keys, on the stepped clock."""
    t = stepped(t)
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, p0), (t1, p1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            return lerp2(p0, p1, ease_io((t - t0) / max(1e-6, t1 - t0)))
    return keys[-1][1]


CHARS = 'ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#%&@*+=?'


def scramble(text, t, start, dur=0.6, seed=0, out=None):
    """Letters settle left to right over `dur`; `out` = time to scramble back out."""
    if t < start:
        return ''
    ts = stepped(t)
    rng = random.Random(int(ts * 1000) + seed)
    if out is not None and ts >= out:
        k = clamp((ts - out) / 0.35)
        keep = int(len(text) * (1 - k))
        return ''.join(c if (i < keep or c == ' ') else (rng.choice(CHARS) if i < keep + 5 else '') for i, c in enumerate(text)).rstrip()
    settled = int(len(text) * clamp((ts - start) / dur))
    res = ''
    for i, c in enumerate(text):
        if i < settled or c == ' ':
            res += c
        elif i < settled + 6:
            res += rng.choice(CHARS)
    return res


class Frame:
    def __init__(self, bg):
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        self.ctx = cairo.Context(self.surf)
        self.ctx.set_source_rgb(*bg)
        self.ctx.paint()

    def save(self, path):
        self.surf.write_to_png(path)


def font(ctx, size, family=SANS, weight=BOLD):
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)


def advance(ctx, s):
    return ctx.text_extents(s)[4]


def text(ctx, s, x, y, size, color, family=SANS, weight=BOLD, align='left', tracking=0.0):
    font(ctx, size, family, weight)
    if tracking:
        width = sum(advance(ctx, c) for c in s) + tracking * size * (len(s) - 1)
    else:
        width = advance(ctx, s)
    if align == 'center':
        x -= width / 2
    elif align == 'right':
        x -= width
    ctx.set_source_rgb(*color)
    if tracking:
        for c in s:
            ctx.move_to(x, y)
            ctx.show_text(c)
            x += advance(ctx, c) + tracking * size
    else:
        ctx.move_to(x, y)
        ctx.show_text(s)
    return width


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def fill_rrect(ctx, x, y, w, h, r, color, alpha=1.0):
    rrect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(*color, alpha)
    ctx.fill()


def stroke_rrect(ctx, x, y, w, h, r, color, width=2, alpha=1.0, dash=None):
    rrect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(*color, alpha)
    ctx.set_line_width(width)
    if dash:
        ctx.set_dash(dash)
    ctx.stroke()
    ctx.set_dash([])


def shadow(ctx, x, y, w, h, r, strength=0.18, spread=26):
    """A soft drop shadow drawn as stacked translucent rounded rects (no blur filter)."""
    for i in range(spread, 0, -2):
        a = strength * (1 - i / spread) ** 2 / 6
        rrect(ctx, x - i * 0.3, y + i * 0.6 - i * 0.3, w + i * 0.6, h + i * 0.6, r + i * 0.5)
        ctx.set_source_rgba(0, 0, 0, a)
        ctx.fill()


def sticker(ctx, label, x, y, t, start, size, ink, paper, accent, family=MONO):
    """Dashed sticker that slams in (3x, -12 deg) and settles at -3 deg in 0.5 s."""
    if t < start:
        return
    u = ease_out((stepped(t) - start) / 0.5)
    font(ctx, size, family, NORMAL if family == MONO else BOLD)
    w = advance(ctx, label) + size * 2.2
    h = size * 2.0
    ctx.save()
    ctx.translate(x + w / 2, y + h / 2)
    ctx.rotate(math.radians(-12 + 9 * u))
    ctx.scale(3 - 2 * u, 3 - 2 * u)
    ctx.translate(-w / 2, -h / 2)
    ctx.set_source_rgb(*paper)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()
    ctx.set_source_rgb(*accent)
    ctx.set_line_width(2.5)
    ctx.set_dash([9, 6])
    ctx.rectangle(1.5, 1.5, w - 3, h - 3)
    ctx.stroke()
    ctx.set_dash([])
    cx, cy, r = size * 0.8, h / 2, size * 0.3
    for k in range(6):
        a = k * math.pi / 3
        ctx.move_to(cx, cy)
        ctx.line_to(cx + r * math.cos(a), cy + r * math.sin(a))
    ctx.set_line_width(2.4)
    ctx.stroke()
    font(ctx, size, family, NORMAL if family == MONO else BOLD)
    ctx.set_source_rgb(*ink)
    ctx.move_to(size * 1.45, h / 2 + size * 0.36)
    ctx.show_text(label)
    ctx.restore()


def cursor(ctx, x, y, tag=None, click=None, tag_color=(0.2, 0.4, 1.0), tag_ink=(1, 1, 1)):
    ctx.new_path()
    if click is not None and 0 <= click < 0.4:
        r = 14 + 60 * ease_out(click / 0.4)
        ctx.set_source_rgba(*tag_color, 1 - click / 0.4)
        ctx.set_line_width(5)
        ctx.arc(x, y, r, 0, 2 * math.pi)
        ctx.stroke()
    pts = [(0, 0), (0, 70), (17, 54), (29, 83), (43, 77), (31, 50), (54, 50)]
    ctx.save()
    ctx.translate(x, y)
    if click is not None and 0 <= click < 0.12:
        ctx.scale(0.9, 0.9)
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_source_rgb(1, 1, 1)
    ctx.set_line_width(11)
    ctx.stroke_preserve()
    ctx.set_source_rgb(0.07, 0.07, 0.08)
    ctx.fill()
    if tag:
        font(ctx, 24, SANS, BOLD)
        tw = advance(ctx, tag)
        fill_rrect(ctx, 40, 78, tw + 28, 40, 6, tag_color)
        stroke_rrect(ctx, 40, 78, tw + 28, 40, 6, (1, 1, 1), 2.5)
        ctx.set_source_rgb(*tag_ink)
        ctx.move_to(54, 106)
        ctx.show_text(tag)
    ctx.restore()


def flash(ctx, t, start, color, dur=0.2):
    ctx.new_path()
    if start <= t < start + dur:
        ctx.set_source_rgba(*color, 1 - (t - start) / dur)
        ctx.paint()


_cache = {}


def image_surface(path, width=None, height=None, radius=0):
    """Load an image as a premultiplied cairo surface, optionally scaled and corner-rounded."""
    key = (path, width, height, radius)
    if key in _cache:
        return _cache[key]
    im = Image.open(path).convert('RGBA')
    if width and not height:
        height = round(im.height * width / im.width)
    if height and not width:
        width = round(im.width * height / im.height)
    if width:
        im = im.resize((int(width), int(height)), Image.LANCZOS)
    if radius:
        mask = Image.new('L', im.size, 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.width - 1, im.height - 1], radius=radius, fill=255)
        im.putalpha(Image.fromarray(np.minimum(np.asarray(im)[:, :, 3], np.asarray(mask))))
    arr = np.asarray(im).astype(np.float32)
    a = arr[:, :, 3:4] / 255
    bgra = np.dstack([arr[:, :, 2:3] * a, arr[:, :, 1:2] * a, arr[:, :, 0:1] * a, arr[:, :, 3:4]]).astype(np.uint8)
    surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, im.width, im.height)
    _cache[key] = surf
    return surf


def paint_image(ctx, surf, x, y, alpha=1.0, scale=1.0, angle=0.0):
    ctx.save()
    w, h = surf.get_width(), surf.get_height()
    ctx.translate(x + w * scale / 2, y + h * scale / 2)
    ctx.rotate(angle)
    ctx.scale(scale, scale)
    ctx.set_source_surface(surf, -w / 2, -h / 2)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


# ---- Devanagari through Pillow + raqm (cairo's toy text API cannot shape matras) ----
from PIL import ImageDraw, ImageFont

DEVA_FILE = '/root/.fonts/PlexSansDeva500.ttf'
_deva_cache = {}


def deva_surface(s, size, color):
    key = (s, size, color)
    if key in _deva_cache:
        return _deva_cache[key]
    f = ImageFont.truetype(DEVA_FILE, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = f.getbbox(s, language='ne')
    asc, desc = f.getmetrics()
    im = Image.new('RGBA', (int(r - l + size), asc + desc + 8), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((-l + 2, 4), s, font=f, fill=tuple(int(c * 255) for c in color) + (255,), language='ne')
    arr = np.asarray(im).astype(np.float32)
    a = arr[:, :, 3:4] / 255
    bgra = np.dstack([arr[:, :, 2:3] * a, arr[:, :, 1:2] * a, arr[:, :, 0:1] * a, arr[:, :, 3:4]]).astype(np.uint8)
    surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, im.width, im.height)
    _deva_cache[key] = (surf, asc, r - l)
    return _deva_cache[key]


def deva_text(ctx, s, x, baseline, size, color, align='left'):
    surf, asc, width = deva_surface(s, size, color)
    if align == 'right':
        x -= width
    elif align == 'center':
        x -= width / 2
    ctx.set_source_surface(surf, x - 2, baseline - asc - 4)
    ctx.paint()
    return width


def deva_width(s, size):
    return deva_surface(s, size, (0, 0, 0))[2]
