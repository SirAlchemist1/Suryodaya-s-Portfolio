"""
Template tools on top of engine.py, one set per wellmade style:

- editorial manifesto: proof page, typed captions with a caret, pen strike and pen ring,
  handwriting that writes on behind a pen nib
- kinetic type: words type on with a scrambled head, highlight bars grow with the type,
  pixel-block wipes between scenes
"""
import math
import random

from engine import *  # noqa: F401,F403
from engine import _cache  # noqa: F401
from PIL import ImageDraw, ImageFont

KALAM = 'Kalam'
SERIF = 'Newsreader 16pt 16pt'


# ---------- writing: pen write-on ----------
def write_on(ctx, s, x, y, size, color, progress, family=KALAM, weight=NORMAL, nib=None, angle=0.0):
    """Handwriting reveal: the text appears left to right behind a soft edge, with a pen nib."""
    if progress <= 0:
        return 0
    font(ctx, size, family, weight)
    width = advance(ctx, s)
    reveal = width * clamp(progress)
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(angle)
    grad = cairo.LinearGradient(reveal - size * 0.35, 0, reveal, 0)
    grad.add_color_stop_rgba(0, *color, 1)
    grad.add_color_stop_rgba(1, *color, 0)
    ctx.push_group()
    ctx.set_source_rgb(*color)
    ctx.move_to(0, 0)
    ctx.show_text(s)
    ctx.pop_group_to_source()
    ctx.mask(grad)
    if nib and progress < 1:
        wob = math.sin(progress * 60) * size * 0.18
        ctx.set_source_rgb(*nib)
        ctx.new_path()
        ctx.arc(reveal - size * 0.1, -size * 0.32 + wob, size * 0.07, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()
    return width


def deva_write_on(ctx, s, x, baseline, size, color, progress, fontfile):
    """Write-on for shaped Devanagari (rendered by Pillow + raqm)."""
    if progress <= 0:
        return
    key = ('dw', s, size, color, fontfile)
    if key not in _cache:
        f = ImageFont.truetype(fontfile, size, layout_engine=ImageFont.Layout.RAQM)
        l, t, r, b = f.getbbox(s, language='ne')
        asc, desc = f.getmetrics()
        im = Image.new('RGBA', (int(r - l + size), asc + desc + 12), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((-l + 2, 6), s, font=f, fill=tuple(int(c * 255) for c in color) + (255,), language='ne')
        arr = np.asarray(im).astype(np.float32)
        a = arr[:, :, 3:4] / 255
        bgra = np.dstack([arr[:, :, 2:3] * a, arr[:, :, 1:2] * a, arr[:, :, 0:1] * a, arr[:, :, 3:4]]).astype(np.uint8)
        surf = cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, im.width, im.height)
        _cache[key] = (surf, asc, r - l)
    surf, asc, width = _cache[key]
    reveal = width * clamp(progress)
    grad = cairo.LinearGradient(x + reveal - size * 0.3, 0, x + reveal, 0)
    grad.add_color_stop_rgba(0, 0, 0, 0, 1)
    grad.add_color_stop_rgba(1, 0, 0, 0, 0)
    ctx.save()
    ctx.set_source_surface(surf, x - 2, baseline - asc - 6)
    ctx.mask(grad)
    ctx.restore()
    return width


# ---------- writing: typed captions ----------
def typed(ctx, s, x, y, size, color, t, start, cps=26, family=SERIF, weight=NORMAL, caret=None, align='left'):
    """Types on with a thin caret; returns (width_so_far, full_width, x_start)."""
    font(ctx, size, family, weight)
    full = advance(ctx, s)
    if align == 'center':
        x -= full / 2
    if t < start:
        return 0, full, x
    n = min(len(s), int((stepped(t) - start) * cps) + 1)
    shown = s[:n]
    ctx.set_source_rgb(*color)
    ctx.move_to(x, y)
    ctx.show_text(shown)
    w = advance(ctx, shown)
    if caret and (n < len(s) or int(t * 2.5) % 2 == 0):
        ctx.set_source_rgb(*caret)
        ctx.rectangle(x + w + size * 0.06, y - size * 0.78, max(2, size * 0.05), size * 0.95)
        ctx.fill()
    return w, full, x


def word_box(ctx, s, word, x, y, size, family=SERIF, weight=NORMAL):
    """Screen box (x0, y0, x1, y1) of `word` inside the line `s` drawn at x, y."""
    font(ctx, size, family, weight)
    i = s.index(word)
    x0 = x + advance(ctx, s[:i])
    x1 = x0 + advance(ctx, word)
    return x0, y - size * 0.72, x1, y + size * 0.12


def pen_strike(ctx, box, progress, color, width=7, seed=0):
    if progress <= 0:
        return
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    ym = (y0 + y1) / 2 + rng.uniform(-3, 3)
    p = clamp(progress)
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(width)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0 - 10, ym + 4)
    steps = 24
    for k in range(1, int(steps * p) + 1):
        u = k / steps
        ctx.line_to(x0 - 10 + (x1 - x0 + 24) * u, ym + 4 - 8 * u + math.sin(u * 7 + seed) * 2.5)
    ctx.stroke()


def pen_ring(ctx, box, progress, color, width=6, seed=0):
    """A loose hand-drawn ring, a bit more than one turn, drawn progressively."""
    if progress <= 0:
        return
    rng = random.Random(seed)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 + 26, (y1 - y0) / 2 + 22
    turns = 1.15
    a0 = math.radians(200)
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(width)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    steps = 80
    n = int(steps * clamp(progress))
    for k in range(n + 1):
        u = k / steps
        a = a0 + u * turns * 2 * math.pi
        wob = 1 + 0.05 * math.sin(u * 9 + rng.uniform(0, 3))
        px = cx + rx * wob * math.cos(a) + u * 8
        py = cy + ry * wob * math.sin(a) - u * 6
        if k == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.stroke()


def proof_page(ctx, paper, guide, ink):
    """Crop marks, registration targets and dashed guide lines, as on a proof table."""
    ctx.set_source_rgb(*paper)
    ctx.paint()
    ctx.set_source_rgba(*ink, 0.55)
    ctx.set_line_width(1.5)
    m, L = 60, 40
    for (cx, cy, sx, sy) in [(m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)]:
        ctx.move_to(cx - sx * 20, cy)
        ctx.line_to(cx + sx * L, cy)
        ctx.move_to(cx, cy - sy * 20)
        ctx.line_to(cx, cy + sy * L)
    ctx.stroke()
    for (cx, cy) in [(W / 2, 34), (W / 2, H - 34)]:
        ctx.new_path()
        ctx.arc(cx, cy, 11, 0, 2 * math.pi)
        ctx.move_to(cx - 18, cy)
        ctx.line_to(cx + 18, cy)
        ctx.move_to(cx, cy - 18)
        ctx.line_to(cx, cy + 18)
        ctx.stroke()
    ctx.set_source_rgba(*guide, 0.55)
    ctx.set_dash([6, 8])
    ctx.set_line_width(1.2)
    for x in (160, W - 160):
        ctx.move_to(x, 90)
        ctx.line_to(x, H - 90)
    for y in (120, H - 120):
        ctx.move_to(90, y)
        ctx.line_to(W - 90, y)
    ctx.stroke()
    ctx.set_dash([])


# ---------- kinetic type ----------
KCHARS = 'abcdefghijkmnopqrstuvwxyz0123456789#%&*+=?'


def kinetic_line(ctx, parts, x, y, size, t, start, ink, bar, bar_ink, wps=4.2, family=SANS, weight=BOLD, seed=0, chip=None):
    """
    parts: list of (text, kind) with kind in {'w' plain, 'b' bar, 'c' chip}.
    Each part types in its own slot with a scrambled head; untyped letters keep their space.
    Returns the x after the last part.
    """
    font(ctx, size, family, weight)
    space = advance(ctx, ' ')
    cx = x
    clock = start
    rng = random.Random(int(stepped(t) * 1000) + seed)
    for s, kind in parts:
        if kind == 'c':
            font(ctx, size * 0.42, MONO, NORMAL)
            cw = advance(ctx, s) + size * 0.5
            ch = size * 0.72
            if t >= clock:
                k = ease_out((stepped(t) - clock) / 0.25)
                ctx.save()
                ctx.translate(cx + cw / 2, y - size * 0.32)
                ctx.scale(0.6 + 0.4 * k, 0.6 + 0.4 * k)
                fill_rrect(ctx, -cw / 2, -ch / 2, cw, ch, 8, chip[0] if chip else bar)
                stroke_rrect(ctx, -cw / 2, -ch / 2, cw, ch, 8, chip[1] if chip else ink, 2)
                ctx.set_source_rgb(*(chip[2] if chip else bar_ink))
                ctx.move_to(-cw / 2 + size * 0.25, size * 0.15)
                ctx.show_text(s)
                ctx.restore()
            cx += cw + space
            clock += 0.12
            font(ctx, size, family, weight)
            continue
        full = advance(ctx, s)
        dur = max(0.1, min(0.22, len(s) * 0.03))
        if t >= clock:
            p = clamp((stepped(t) - clock) / dur)
            settled = int(len(s) * p)
            shown = s[:settled]
            head = ''.join(rng.choice(KCHARS) for _ in range(min(2, len(s) - settled))) if p < 1 else ''
            if kind == 'b':
                bw = advance(ctx, shown + head) + size * 0.3
                fill_rrect(ctx, cx - size * 0.12, y - size * 0.86, bw, size * 1.08, 4, bar)
                col = bar_ink
            else:
                col = ink
            ctx.set_source_rgb(*col)
            ctx.move_to(cx, y)
            ctx.show_text(shown)
            if head:
                ctx.set_source_rgba(*col, 0.55)
                ctx.show_text(head)
        cx += full + space
        clock += 1 / wps
    return cx


def pixel_wipe(ctx, t, start, color, cell=120, dur=0.35, seed=1):
    """Cover the frame cell by cell (start..start+dur), then uncover (start+dur..start+2dur)."""
    if not (start <= t < start + 2 * dur):
        return
    cols, rows = math.ceil(W / cell), math.ceil(H / cell)
    order = list(range(cols * rows))
    random.Random(seed).shuffle(order)
    ts = stepped(t)
    if ts < start + dur:
        n = int(len(order) * clamp((ts - start) / dur))
        cells = order[:n]
    else:
        n = int(len(order) * clamp((ts - start - dur) / dur))
        cells = order[n:]
    ctx.set_source_rgb(*color)
    for i in cells:
        ctx.rectangle((i % cols) * cell, (i // cols) * cell, cell, cell)
    ctx.fill()
