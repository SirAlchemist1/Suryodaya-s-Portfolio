"""Parichaya AI, kinetic type: words type on with a scrambled head, bars grow, pixel wipes."""
import math
import sys

from kit import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 15.0
N = int(SEC * FPS)
FIELD = rgb('#0E3B27')
PAPER = rgb('#F4F7F5')
GREEN = rgb('#35B37A')
LIME = rgb('#B8F5D3')
INK = rgb('#0F1F17')
MUTED = rgb('#5C6B63')
WHITE = (1, 1, 1)
ICON = '/tmp/films/assets/parichaya-icon.png'
CARDS = ['citizenship', 'national-id', 'passport', 'voter-id', 'driving-license']
CHIP_LIGHT = (WHITE, rgb('#CFE3D8'), INK)


def card(c, name, x, y, width, angle=0.0):
    surf = image_surface(f'/tmp/films/assets/{name}.png', width=width, radius=int(width * 0.05))
    shadow(c, x, y, width, surf.get_height(), width * 0.05, 0.22, 18)
    paint_image(c, surf, x, y, angle=angle)
    return surf.get_height()


def check(c, x, y, r):
    c.new_path()
    c.set_source_rgb(*GREEN)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.fill()
    c.set_source_rgb(1, 1, 1)
    c.set_line_width(r * 0.24)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.move_to(x - r * 0.42, y)
    c.line_to(x - r * 0.1, y + r * 0.32)
    c.line_to(x + r * 0.45, y - r * 0.35)
    c.stroke()


def tile(c, i, t, x, y, w, h):
    """The picture for check i, on the right of the four-checks scene."""
    fill_rrect(c, x, y, w, h, 24, WHITE)
    stroke_rrect(c, x, y, w, h, 24, rgb('#D6E5DC'), 2)
    ts = stepped(t)
    if i == 0:  # read the card
        ch = card(c, 'passport', x + 80, y + 120, w - 160)
        k = (ts * 0.8) % 1
        c.set_source_rgba(*GREEN, 0.16)
        c.rectangle(x + 80, y + 120, w - 160, ch * k)
        c.fill()
        c.set_source_rgb(*GREEN)
        c.rectangle(x + 60, y + 120 + ch * k - 2, w - 120, 4)
        c.fill()
        text(c, 'Devanagari + English', x + w / 2, y + h - 60, 30, MUTED, family=MONO, weight=NORMAL, align='center')
    elif i == 1:  # dual liveness
        cx, cy, r = x + w / 2, y + h / 2 - 20, 190
        c.new_path()
        c.set_source_rgba(*GREEN, 0.18)
        c.set_line_width(14)
        c.arc(cx, cy, r, 0, 2 * math.pi)
        c.stroke()
        p = clamp((ts - 8.0) / 0.8)
        c.new_path()
        c.set_source_rgb(*GREEN)
        c.arc(cx, cy, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * p)
        c.stroke()
        c.new_path()
        c.set_source_rgb(*INK)
        c.set_line_width(5)
        c.save()
        c.translate(cx, cy - 30)
        c.scale(1, 1.25)
        c.arc(0, 0, 62, 0, 2 * math.pi)
        c.restore()
        c.stroke()
        c.move_to(cx - 140, cy + 150)
        c.curve_to(cx - 125, cy + 70, cx + 125, cy + 70, cx + 140, cy + 150)
        c.stroke()
        text(c, '1 of 2', x + 150, y + h - 50, 28, INK, family=MONO, weight=NORMAL, align='center')
        text(c, '2 of 2', x + w - 150, y + h - 50, 28, INK, family=MONO, weight=NORMAL, align='center')
        if ts >= 8.2:
            check(c, x + 230, y + h - 60, 18)
        if ts >= 8.6:
            check(c, x + w - 70, y + h - 60, 18)
    elif i == 2:  # forensic pass
        ch = card(c, 'citizenship', x + 80, y + 120, w - 160)
        gx, gy = x + 80 + (w - 160) * 0.5, y + 120 + ch * 0.55
        c.new_path()
        c.set_source_rgb(*INK)
        c.set_line_width(10)
        c.arc(gx, gy, 70, 0, 2 * math.pi)
        c.stroke()
        c.move_to(gx + 50, gy + 50)
        c.line_to(gx + 110, gy + 110)
        c.stroke()
        text(c, 'forged document? swapped photo?', x + w / 2, y + h - 60, 26, MUTED, family=MONO, weight=NORMAL, align='center')
    else:  # face search
        for k in range(15):
            gx = x + 110 + (k % 5) * ((w - 220) / 4)
            gy = y + 130 + (k // 5) * 130
            hit = k == 7
            c.new_path()
            c.set_source_rgb(*(GREEN if hit else rgb('#C9D6CF')))
            c.arc(gx, gy, 34, 0, 2 * math.pi)
            c.fill()
            c.set_source_rgb(1, 1, 1)
            c.arc(gx, gy - 8, 12, 0, 2 * math.pi)
            c.fill()
        text(c, 'one person, one account', x + w / 2, y + h - 60, 28, MUTED, family=MONO, weight=NORMAL, align='center')


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    if t < 2.95:  # intro on the field
        fr = Frame(FIELD)
        c = fr.ctx
        if t < 1.4:
            kinetic_line(c, [('Introducing', 'w')], 160, 590, 150, t, 0.15, WHITE, GREEN, INK)
        else:
            paint_image(c, image_surface(ICON, height=230), 160, 400)
            kinetic_line(c, [('Parichaya', 'w'), ('AI', 'b')], 440, 590, 210, t, 1.45, WHITE, GREEN, INK, wps=3.2)
    elif t < 6.55:  # five IDs
        fr = Frame(PAPER)
        c = fr.ctx
        kinetic_line(c, [('It', 'w'), ('reads', 'w'), ('all five', 'b'), ('Nepali', 'w'), ('IDs.', 'w')], 160, 250, 112, t, 3.0, INK, GREEN, WHITE)
        kinetic_line(c, [('Citizenship', 'c'), ('National ID', 'c'), ('Passport', 'c'), ('Voter ID', 'c'), ('Driving licence', 'c')], 160, 370, 90, t, 3.9, INK, GREEN, WHITE, chip=CHIP_LIGHT)
        for i, name in enumerate(CARDS):
            k = ease_out((ts - 4.4 - i * 0.14) / 0.4)
            if k > 0:
                card(c, name, 160 + i * 326, 470 + (1 - k) * 140, 298, angle=math.radians((i - 2) * 1.2))
        kinetic_line(c, [('In', 'w'), ('Devanagari', 'w'), ('and', 'w'), ('in', 'w'), ('English.', 'w')], 160, 900, 64, t, 5.3, MUTED, GREEN, WHITE, weight=NORMAL, wps=6)
    elif t < 10.95:  # four checks, one at a time
        fr = Frame(PAPER)
        c = fr.ctx
        kinetic_line(c, [('Four', 'w'), ('checks.', 'w')], 160, 260, 120, t, 6.6, INK, GREEN, WHITE)
        kinetic_line(c, [('None skipped.', 'b')], 160, 400, 120, t, 7.0, INK, GREEN, WHITE)
        rows = ['Read the card', 'Dual liveness', 'Forensic pass', 'Face search']
        starts = [7.3, 7.95, 8.9, 9.85]
        active = max([i for i, s in enumerate(starts) if ts >= s], default=-1)
        for i, (label, s0) in enumerate(zip(rows, starts)):
            y = 560 + i * 100
            if ts >= s0:
                col = INK if i == active else MUTED
                text(c, f'0{i + 1}', 160, y, 40, GREEN, family=MONO, weight=NORMAL)
                kinetic_line(c, [(label, 'b' if i == active else 'w')], 260, y, 64, t, s0, col, GREEN, WHITE, wps=6)
                if i < active:
                    check(c, 760, y - 22, 20)
        if active >= 0:
            tile(c, active, t, 1060, 170, 700, 740)
    elif t < 13.15:  # who uses it
        fr = Frame(FIELD)
        c = fr.ctx
        kinetic_line(c, [('Built', 'w'), ('for', 'w'), ('banks,', 'b'), ('wallets,', 'w'), ('insurers.', 'w')], 160, 450, 104, t, 11.0, WHITE, GREEN, INK)
        kinetic_line(c, [('Two payment providers', 'b'), ('use', 'w'), ('it.', 'w')], 160, 620, 104, t, 11.8, WHITE, LIME, INK)
    else:  # end card
        fr = Frame(PAPER)
        c = fr.ctx
        paint_image(c, image_surface(ICON, height=210), 330, 330)
        kinetic_line(c, [('Parichaya', 'w'), ('AI', 'w')], 600, 480, 150, t, 13.2, INK, GREEN, WHITE, wps=5)
        kinetic_line(c, [('KYC', 'c'), ('KYB', 'c'), ('API', 'c'), ('SDKs', 'c')], 604, 610, 96, t, 13.7, INK, GREEN, WHITE, chip=CHIP_LIGHT)
        text(c, 'parichaya-ai.ancodalabs.com', W / 2, 980, 28, MUTED, family=MONO, weight=NORMAL, align='center')
    pixel_wipe(c, t, 2.6, GREEN, seed=1)
    pixel_wipe(c, t, 6.2, FIELD, seed=2)
    pixel_wipe(c, t, 10.6, GREEN, seed=3)
    pixel_wipe(c, t, 12.8, FIELD, seed=4)
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
