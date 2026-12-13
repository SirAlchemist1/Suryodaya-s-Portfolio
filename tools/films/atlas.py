"""Ancoda Atlas launch film, 14 s, 1920x1080. Brand: ops-desk night, Atlas mint, white logo."""
import math
import sys

import cv2
import numpy as np

from engine import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 14.0
N = int(SEC * FPS)
NIGHT = rgb('#0B1218')
PANEL = rgb('#111B23')
PANEL_2 = rgb('#16232D')
LINE = rgb('#24343F')
MINT = rgb('#7FD0B0')
RED = rgb('#E5484D')
WHITE = (1, 1, 1)
MUTED = rgb('#8FA3AE')
LOGO = '/home/claude/siralchemist1/suryodaya-s-portfolio/public/logos/atlas.png'
SHOT = cv2.imread('/home/claude/siralchemist1/suryodaya-s-portfolio/public/media/previews/atlas.jpg')

# browser frame geometry (screen)
BX, BY, BW, BH = 150, 90, 1620, 900
BAR = 64
VIEW = (BX, BY + BAR, BW, BH - BAR)  # where the screenshot is drawn
SS = BW / 1280  # screenshot -> view scale at camera 1.0


def browser(c, cam_s, cam_cx, cam_cy):
    shadow(c, BX, BY, BW, BH, 18, 0.6, 40)
    fill_rrect(c, BX, BY, BW, BH, 18, PANEL)
    # chrome
    for i, col in enumerate([rgb('#FF5F57'), rgb('#FEBC2E'), rgb('#28C840')]):
        c.set_source_rgb(*col)
        c.new_path()
        c.arc(BX + 34 + i * 26, BY + 32, 8, 0, 2 * math.pi)
        c.fill()
    fill_rrect(c, BX + 520, BY + 14, 580, 36, 18, PANEL_2)
    text(c, 'atlas.ancodalabs.com/bhotekoshi-flood', BX + 810, BY + 39, 20, MUTED, family=MONO, weight=NORMAL, align='center')
    paint_image(c, image_surface(LOGO, height=34), BX + BW - 150, BY + 15)
    # the real desk, through a camera
    vx, vy, vw, vh = VIEW
    s = SS * cam_s
    M = np.float32([[s, 0, vw / 2 - cam_cx * s], [0, s, vh / 2 - cam_cy * s]])
    view = cv2.warpAffine(SHOT, M, (int(vw), int(vh)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rgba = cv2.cvtColor(view, cv2.COLOR_BGR2BGRA)
    surf = cairo.ImageSurface.create_for_data(bytearray(rgba.tobytes()), cairo.FORMAT_ARGB32, int(vw), int(vh))
    c.save()
    rrect(c, vx, vy, vw, vh, 0)
    c.clip()
    c.set_source_surface(surf, vx, vy)
    c.paint()
    c.restore()
    c.new_path()

    def to_screen(p):
        return (vx + vw / 2 + (p[0] - cam_cx) * s, vy + vh / 2 + (p[1] - cam_cy) * s)

    return to_screen


def ask_panel(c, t):
    """A crisp redraw of the Ask Atlas panel, with its real questions and brief."""
    x, y, w, h = 930, 120, 840, 860
    shadow(c, x, y, w, h, 22, 0.6, 40)
    fill_rrect(c, x, y, w, h, 22, PANEL)
    stroke_rrect(c, x, y, w, h, 22, LINE, 2)
    text(c, 'Ask Atlas', x + 44, y + 76, 44, WHITE)
    text(c, 'Ask about this flood, in any language.', x + 44, y + 118, 24, MUTED, weight=NORMAL)
    chips = ["What's the death toll?", 'How many still uncontacted?', 'How much in the PM fund?', 'Fund vs RDNA recovery need?', 'How many were rescued?']
    cx, cy = x + 44, y + 170
    pos = {}
    for q in chips:
        font(c, 24, SANS, NORMAL)
        cw = advance(c, q) + 40
        if cx + cw > x + w - 44:
            cx, cy = x + 44, cy + 66
        active = q == 'How many were rescued?' and stepped(t) >= 6.35
        fill_rrect(c, cx, cy, cw, 50, 25, rgb('#1B3A33') if active else PANEL_2)
        stroke_rrect(c, cx, cy, cw, 50, 25, MINT if active else LINE, 2)
        text(c, q, cx + 20, cy + 33, 24, WHITE, weight=NORMAL)
        pos[q] = (cx + cw / 2, cy + 25)
        cx += cw + 14
    # brief
    by = cy + 96
    text(c, 'BRIEF', x + 44, by, 18, MUTED, family=MONO, weight=NORMAL)
    fill_rrect(c, x + 44, by + 22, w - 88, 150, 14, PANEL_2)
    text(c, 'DNA matches identify 13 missing', x + 72, by + 82, 30, WHITE)
    text(c, 'Bhotekoshi flood victims', x + 72, by + 122, 30, WHITE)
    text(c, 'Headlines only · from 16 reports · just now', x + 72, by + 158, 20, MUTED, weight=NORMAL)
    # input
    iy = y + h - 150
    fill_rrect(c, x + 44, iy, w - 220, 78, 14, PANEL_2)
    stroke_rrect(c, x + 44, iy, w - 220, 78, 14, MINT, 2.5)
    fill_rrect(c, x + w - 160, iy, 116, 78, 14, rgb('#2E6A58'))
    text(c, 'Ask', x + w - 102, iy + 50, 28, WHITE, align='center')
    ts = stepped(t)
    q = 'How many were rescued?'
    if ts >= 6.5:
        n = min(len(q), int((ts - 6.5) / 0.04))
        adv = text(c, q[:n], x + 72, iy + 50, 28, WHITE, weight=NORMAL)
        if n < len(q) or int(ts * 4) % 2 == 0:
            fill_rrect(c, x + 76 + adv, iy + 20, 3, 40, 1, MINT)
    else:
        text(c, 'Ask about this flood...', x + 72, iy + 50, 28, MUTED, weight=NORMAL)
    text(c, '12 translations left this hour', x + 44, iy + 112, 20, MUTED, weight=NORMAL)
    return pos[q], (x + w - 102, iy + 39)


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(NIGHT)
    c = fr.ctx
    if t < 1.7:  # hook
        text(c, scramble('Where did the', t, 0.05, 0.45), 160, 450, 128, WHITE)
        text(c, scramble('flood go?', t, 0.5, 0.45, seed=2), 160, 600, 128, MINT)
    elif t < 5.6:  # the real desk
        u = ease_io((t - 1.7) / 3.6)
        to_screen = browser(c, 1.0 + 0.55 * u, 640 + (450 - 640) * u, 400 + (205 - 400) * u)
        sticker(c, 'Bhotekoshi flood desk', 200, 190, t, 2.0, 30, WHITE, NIGHT, MINT)
        pin = to_screen((625, 122))
        pos = path(t, [(2.6, (1850, 1060)), (3.45, pin), (5.6, pin)])
        if ts >= 3.8:
            k = ease_out((ts - 3.8) / 0.45)
            a = to_screen((205, 45))
            b = to_screen((692, 352))
            bx = (a[0], a[1], a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
            c.set_source_rgba(*MINT, 0.12)
            c.rectangle(bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1])
            c.fill()
            c.set_source_rgb(*MINT)
            c.set_line_width(3)
            c.set_dash([12, 8])
            c.rectangle(bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1])
            c.stroke()
            c.set_dash([])
        if ts >= 4.5:
            sticker(c, 'Rasuwa, Nuwakot, Dhading', 1180, 860, t, 4.5, 28, WHITE, NIGHT, MINT)
        if t >= 2.6:
            cursor(c, *pos, tag='You', click=(ts - 3.65) if ts >= 3.65 else None, tag_color=MINT, tag_ink=NIGHT)
    elif t < 11.0:  # ask
        text(c, scramble('Ask about', t, 5.6, 0.4), 150, 400, 92, WHITE)
        text(c, scramble('the flood.', t, 5.75, 0.4, seed=8), 150, 500, 92, MINT)
        text(c, scramble('In the language', t, 5.95, 0.5, seed=1), 150, 590, 42, MUTED, weight=NORMAL)
        text(c, scramble('you speak.', t, 6.15, 0.5, seed=2), 150, 642, 42, MUTED, weight=NORMAL)
        chip_pt, ask_pt = ask_panel(c, t)
        pos = path(t, [(5.6, (1900, 1080)), (6.15, chip_pt), (7.6, chip_pt), (8.0, ask_pt), (11.0, ask_pt)])
        click = (ts - 6.3) if 6.3 <= ts < 6.7 else (ts - 8.15) if ts >= 8.15 else None
        cursor(c, *pos, tag='You', click=click, tag_color=MINT, tag_ink=NIGHT)
        if ts >= 8.2:
            p = clamp((ts - 8.2) / 1.6)
            bx, by, bw, bh = 150, 760, 600, 76
            fill_rrect(c, bx, by, bw, bh, 12, PANEL_2)
            stroke_rrect(c, bx, by, bw, bh, 12, WHITE, 2)
            fill_rrect(c, bx, by + bh - 8, bw * p, 8, 4, MINT)
            text(c, 'pulling BIPAD + gauges' if p < 1 else 'answered from 16 reports', bx + 26, by + 48, 26, WHITE, family=MONO, weight=NORMAL)
            text(c, f'{int(p * 100)}%', bx + bw - 26, by + 48, 26, WHITE, family=MONO, weight=NORMAL, align='right')
        flash(c, t, 9.9, MINT, 0.2)
    else:  # end card
        paint_image(c, image_surface(LOGO, height=200), W / 2 - image_surface(LOGO, height=200).get_width() / 2, 330)
        text(c, scramble('atlas.ancodalabs.com', t, 11.1, 0.6, seed=9), W / 2, 640, 40, WHITE, family=MONO, weight=NORMAL, align='center')
        text(c, scramble("Nepal's open-source crisis intelligence hub", t, 11.4, 0.7, seed=4), W / 2, 700, 30, MUTED, weight=NORMAL, align='center')
        sticker(c, 'open source', W / 2 - 120, 760, t, 12.1, 28, WHITE, NIGHT, MINT)
        text(c, 'Ancoda Labs', W / 2, 990, 24, MUTED, align='center')
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
