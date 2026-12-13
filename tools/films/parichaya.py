"""Parichaya AI launch film, 14 s, 1920x1080. Brand: paper grid, Parichaya green, ink."""
import math
import sys

from engine import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 14.0
N = int(SEC * FPS)
PAPER = rgb('#F4F7F5')
GRID = rgb('#E3EAE6')
GREEN = rgb('#35B37A')
GREEN_DEEP = rgb('#0E3B27')
INK = rgb('#0F1F17')
MUTED = rgb('#5C6B63')
WHITE = (1, 1, 1)
ICON = '/tmp/films/assets/parichaya-icon.png'
CARDS = ['citizenship', 'national-id', 'passport', 'voter-id', 'driving-license']
LABELS = ['Citizenship', 'National ID', 'Passport', 'Voter ID', 'Driving licence']


def grid_bg(c):
    c.set_source_rgb(*GRID)
    c.set_line_width(1)
    for x in range(0, W, 48):
        c.move_to(x + 0.5, 0)
        c.line_to(x + 0.5, H)
    for y in range(0, H, 48):
        c.move_to(0, y + 0.5)
        c.line_to(W, y + 0.5)
    c.stroke()


def card(c, name, x, y, width, angle=0.0, lift=0.0):
    surf = image_surface(f'/tmp/films/assets/{name}.png', width=width, radius=int(width * 0.05))
    h = surf.get_height()
    shadow(c, x, y + lift * 0.4, width, h, width * 0.05, 0.25 + lift * 0.004, 18 + int(lift * 0.3))
    paint_image(c, surf, x, y, angle=angle)
    return h


def check(c, x, y, r, color=GREEN):
    c.new_path()
    c.set_source_rgb(*color)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.fill()
    c.set_source_rgb(1, 1, 1)
    c.set_line_width(r * 0.24)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.move_to(x - r * 0.42, y)
    c.line_to(x - r * 0.1, y + r * 0.32)
    c.line_to(x + r * 0.45, y - r * 0.35)
    c.stroke()


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(PAPER)
    c = fr.ctx
    if t < 1.7:  # hook
        text(c, scramble('Five Nepali IDs.', t, 0.05, 0.5), 160, 470, 124, INK)
        text(c, scramble('Complete checks. Zero hassle.', t, 0.7, 0.6, seed=7), 160, 620, 92, GREEN)
    elif t < 4.7:  # the five cards burst in; a cursor carries the passport to Verify
        grid_bg(c)
        # drop zone
        zx, zy, zw, zh = 1250, 330, 520, 470
        fill_rrect(c, zx, zy, zw, zh, 28, WHITE)
        stroke_rrect(c, zx, zy, zw, zh, 28, GREEN, 3, dash=[12, 9])
        paint_image(c, image_surface(ICON, height=84), zx + zw / 2 - 42, zy + 120)
        if ts < 4.2:
            text(c, 'Drop an ID to verify', zx + zw / 2, zy + 270, 34, INK, align='center')
            text(c, 'KYC for people, KYB for businesses', zx + zw / 2, zy + 316, 24, MUTED, weight=NORMAL, align='center')
        carry = ts >= 3.25
        for i, name in enumerate(CARDS):
            k = ease_out((ts - 1.75 - i * 0.12) / 0.45)
            if k <= 0:
                continue
            bx, by = 110 + (i % 3) * 370, 360 + (i // 3) * 290
            if i == 2 and carry:  # the passport travels with the cursor
                continue
            card(c, name, bx, by + (1 - k) * 120, 340, angle=math.radians((i - 2) * 1.5) * (1 - k * 0.6))
        p_home = (110 + 2 * 370 + 170, 360 + 90)
        drop = (zx + zw / 2, zy + 210)
        pos = path(t, [(2.3, (1500, 1050)), (2.95, p_home), (3.25, p_home), (4.2, drop), (4.7, drop)])
        if carry:
            lift = 30 if ts < 4.2 else 0
            card(c, 'passport', pos[0] - 170, pos[1] - 90, 340, angle=math.radians(-4 if ts < 4.2 else 0), lift=lift)
        cursor(c, *pos, tag='You', click=(ts - 3.1) if 3.1 <= ts < 3.5 else (ts - 4.25) if ts >= 4.25 else None, tag_color=GREEN)
        sticker(c, '5 document types', 110, 220, t, 2.4, 30, INK, PAPER, GREEN)
    elif t < 8.5:  # read the document
        grid_bg(c)
        x0, y0 = 150, 200
        h = card(c, 'passport', x0, y0, 760)
        # scan line
        k = clamp((ts - 4.8) / 1.4)
        sy = y0 + h * k
        c.set_source_rgba(*GREEN, 0.18)
        c.rectangle(x0, y0, 760, sy - y0)
        c.fill()
        c.set_source_rgb(*GREEN)
        c.rectangle(x0 - 20, sy - 2, 800, 4)
        c.fill()
        text(c, 'Passport', x0, y0 + h + 60, 34, INK)
        # fields
        fx = 1060
        text(c, 'Read from the document', fx, 230, 40, INK)
        rows = [('Document', 'Passport'), ('Country', 'Nepal'), ('Number', 'XXX-XXX-XXX-X'), ('Status', 'Read')]
        for i, (a, b) in enumerate(rows):
            ry = 310 + i * 118
            t0 = 5.2 + i * 0.4
            fill_rrect(c, fx, ry, 700, 84, 16, WHITE)
            text(c, a, fx + 28, ry + 52, 24, MUTED, family=MONO, weight=NORMAL)
            if ts >= t0:
                text(c, scramble(b, t, t0, 0.3, seed=i), fx + 250, ry + 54, 32, INK)
                if ts >= t0 + 0.35:
                    check(c, fx + 650, ry + 42, 18)
        sticker(c, 'KYC + KYB', 1500, 120, t, 5.0, 32, INK, PAPER, GREEN)
    elif t < 11.3:  # dual liveness
        fr = Frame(GREEN_DEEP)
        c = fr.ctx
        cx, cy, r = 640, 540, 300
        ctx_ok = [ts >= 9.5, ts >= 10.4]
        # camera ring with progress
        c.set_source_rgba(1, 1, 1, 0.12)
        c.set_line_width(18)
        c.arc(cx, cy, r, 0, 2 * math.pi)
        c.stroke()
        p = clamp((ts - 8.6) / 1.9)
        c.set_source_rgb(*GREEN)
        c.arc(cx, cy, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * p)
        c.stroke()
        # a generic head-and-shoulders outline (not a real face)
        c.set_source_rgba(1, 1, 1, 0.9)
        c.set_line_width(6)
        c.save()
        c.translate(cx, cy - 40)
        c.scale(1, 1.25)
        c.arc(0, 0, 95, 0, 2 * math.pi)
        c.restore()
        c.stroke()
        c.move_to(cx - 210, cy + 250)
        c.curve_to(cx - 190, cy + 120, cx + 190, cy + 120, cx + 210, cy + 250)
        c.stroke()
        # scan dots that move over the face
        for i in range(14):
            a = i / 14 * 2 * math.pi + ts * 1.6
            c.set_source_rgba(*GREEN, 0.9)
            c.arc(cx + math.cos(a) * 110, cy - 40 + math.sin(a) * 135, 6, 0, 2 * math.pi)
            c.fill()
        text(c, 'Dual liveness', 1080, 400, 80, WHITE)
        text(c, 'Built in-house at Ancoda Labs', 1080, 460, 32, rgb('#9CC9B3'), weight=NORMAL)
        for i, label in enumerate(['Liveness 1 of 2', 'Liveness 2 of 2']):
            ry = 540 + i * 120
            fill_rrect(c, 1080, ry, 600, 92, 18, rgb('#16503A'))
            text(c, label, 1110, ry + 58, 32, WHITE, weight=NORMAL)
            if ctx_ok[i]:
                check(c, 1630, ry + 46, 24)
            else:
                text(c, 'checking', 1650, ry + 56, 22, rgb('#9CC9B3'), family=MONO, weight=NORMAL, align='right')
        flash(c, t, 10.7, GREEN, 0.25)
        if ts >= 10.7:
            sticker(c, 'Verified', 1080, 820, t, 10.7, 40, INK, PAPER, GREEN)
    else:  # end card
        grid_bg(c)
        paint_image(c, image_surface(ICON, height=200), W / 2 - 520, 330)
        text(c, scramble('Parichaya AI', t, 11.3, 0.55), W / 2 - 270, 470, 128, INK)
        text(c, scramble('KYC and KYB verification for banks and financial institutions', t, 11.6, 0.8, seed=3), W / 2 - 270, 540, 32, MUTED, weight=NORMAL)
        sticker(c, 'in use by 2 PSPs', W / 2 - 270, 600, t, 12.3, 30, INK, PAPER, GREEN)
        text(c, 'parichaya-ai.ancodalabs.com', W / 2, 980, 28, MUTED, family=MONO, weight=NORMAL, align='center')
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
