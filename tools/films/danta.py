"""Danta Med launch film, 14 s, 1920x1080. Brand: deck green, cream, Danta green."""
import math
import sys

from engine import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 14.0
N = int(SEC * FPS)
GREEN_DEEP = rgb('#0B2A1E')
GREEN = rgb('#17AC49')
GREEN_DARK = rgb('#048C3E')
CREAM = rgb('#FAF6EE')
INK = rgb('#10231A')
MUTED = rgb('#5E6E64')
RED = rgb('#D64545')
WHITE = (1, 1, 1)
LOGO = '/tmp/films/assets/danta.png'


def phone(ctx, x, y, t, mode, rec_start=0.0):
    """A clean phone with the Danta-Med app. mode: 'pick' or 'rec'."""
    w, h = 470, 940
    shadow(ctx, x, y, w, h, 64, 0.5, 40)
    fill_rrect(ctx, x, y, w, h, 64, rgb('#0E1512'))
    sx, sy, sw, sh = x + 16, y + 16, w - 32, h - 32
    fill_rrect(ctx, sx, sy, sw, sh, 50, CREAM)
    fill_rrect(ctx, x + w / 2 - 70, y + 34, 140, 36, 18, rgb('#0E1512'))  # island
    text(ctx, '9:41', sx + 44, sy + 50, 24, INK)
    # app bar
    paint_image(ctx, image_surface(LOGO, height=46), sx + 34, sy + 88)
    text(ctx, 'Danta-Med', sx + 92, sy + 122, 30, INK)
    if mode == 'pick':
        text(ctx, 'Pick the patient', sx + 34, sy + 200, 36, INK)
        text(ctx, 'Name or ID, a few taps.', sx + 34, sy + 240, 22, MUTED, weight=NORMAL)
        rows = ['Test patient 5', 'Test patient 4', 'Test patient 3']
        for i, name in enumerate(rows):
            ry = sy + 290 + i * 104
            fill_rrect(ctx, sx + 26, ry, sw - 52, 88, 22, WHITE)
            stroke_rrect(ctx, sx + 26, ry, sw - 52, 88, 22, GREEN if i == 0 and t > 2.55 else rgb('#E4DFD3'), 3 if i == 0 and t > 2.55 else 1.5)
            fill_rrect(ctx, sx + 46, ry + 20, 48, 48, 24, rgb('#E7F3EA'))
            text(ctx, name.split()[-1], sx + 70, ry + 53, 22, GREEN_DARK, align='center')
            text(ctx, name, sx + 112, ry + 54, 26, INK)
        # record button
        bx, by = sx + sw / 2, sy + sh - 150
        ctx.set_source_rgb(*RED)
        ctx.arc(bx, by, 62, 0, 2 * math.pi)
        ctx.fill()
        fill_rrect(ctx, bx - 14, by - 26, 28, 52, 14, WHITE)
        text(ctx, 'Start a consult', bx, by + 106, 24, INK, align='center')
        return (sx + sw / 2, sy + 334), (bx, by)
    # recording
    ts = stepped(t)
    text(ctx, 'Test patient 5', sx + 34, sy + 200, 30, INK)
    fill_rrect(ctx, sx + 34, sy + 226, 182, 40, 20, rgb('#FBE3E3'))
    ctx.set_source_rgb(*RED)
    ctx.arc(sx + 58, sy + 246, 8, 0, 2 * math.pi)
    ctx.fill()
    text(ctx, 'RECORDING', sx + 76, sy + 254, 20, RED, tracking=0.08)
    secs = max(0, ts - rec_start) * 3.1  # the consult clock runs faster than the film
    text(ctx, f'{int(secs // 60):02d}:{int(secs % 60):02d}', sx + sw / 2, sy + 430, 96, INK, align='center')
    for i in range(23):  # waveform
        amp = 0.25 + 0.75 * abs(math.sin(i * 1.7 + ts * 9) * math.cos(i * 0.6 - ts * 5))
        bh = 18 + 150 * amp
        bx = sx + 52 + i * 15.5
        fill_rrect(ctx, bx, sy + 600 - bh / 2, 8, bh, 4, RED)
    for i, (label, col) in enumerate([('Pause', GREEN_DARK), ('Stop', RED)]):
        cx = sx + sw / 2 - 80 + i * 160
        ctx.set_source_rgb(*col)
        ctx.arc(cx, sy + sh - 150, 50, 0, 2 * math.pi)
        ctx.fill()
        text(ctx, label, cx, sy + sh - 70, 22, INK, align='center')
    return None, None


def bubble(ctx, x, y, who, line, t, start, color_bg, color_ink, align_right=False):
    if t < start:
        return
    k = ease_out((stepped(t) - start) / 0.3)
    words = line.split(' ')
    shown = ' '.join(words[: max(1, math.ceil(len(words) * clamp((stepped(t) - start) / 0.9)))])
    w = max(deva_width(line, 40), 160) + 64
    bx = x - w if align_right else x
    by = y + (1 - k) * 30
    fill_rrect(ctx, bx, by, w, 124, 28, color_bg)
    text(ctx, who, bx + 32, by + 40, 20, color_ink, family=MONO, weight=NORMAL)
    deva_text(ctx, shown, bx + 32, by + 96, 40, color_ink)


def rx_card(ctx, t, start):
    x, y, w, h = 560, 150, 800, 800
    shadow(ctx, x, y, w, h, 28, 0.25, 34)
    fill_rrect(ctx, x, y, w, h, 28, WHITE)
    paint_image(ctx, image_surface(LOGO, height=56), x + 50, y + 44)
    text(ctx, 'Consult note', x + 124, y + 88, 40, INK)
    text(ctx, 'Test patient 5', x + w - 50, y + 86, 24, MUTED, weight=NORMAL, align='right')
    ctx.set_source_rgb(*rgb('#E9E4D8'))
    ctx.rectangle(x + 50, y + 130, w - 100, 2)
    ctx.fill()
    fields = [
        ('Complaint', 'Headache for three days'),
        ('History', 'Worse in the evening, no fever'),
        ('Spoken in', 'Nepali'),
        ('Plan', 'Rest, fluids, review in one week'),
    ]
    ts = stepped(t)
    for i, (label, value) in enumerate(fields):
        fy = y + 200 + i * 130
        text(ctx, label, x + 50, fy, 22, MUTED, family=MONO, weight=NORMAL)
        fill_rrect(ctx, x + 50, fy + 18, w - 100, 72, 14, rgb('#F6F3EA'))
        t0 = start + 0.45 + i * 0.55
        if ts >= t0:
            n = int(len(value) * clamp((ts - t0) / 0.4))
            adv = text(ctx, value[:n], x + 74, fy + 66, 32, INK, weight=NORMAL)
            if n < len(value):
                ctx.set_source_rgb(*GREEN)
                ctx.rectangle(x + 78 + adv, fy + 34, 3, 40)
                ctx.fill()
            else:
                ctx.set_source_rgb(*GREEN)
                ctx.arc(x + w - 82, fy + 54, 14, 0, 2 * math.pi)
                ctx.fill()
                ctx.set_source_rgb(1, 1, 1)
                ctx.set_line_width(3.5)
                ctx.move_to(x + w - 89, fy + 54)
                ctx.line_to(x + w - 84, fy + 60)
                ctx.line_to(x + w - 75, fy + 47)
                ctx.stroke()


def pdf(ctx, t, start):
    u = ease_out((stepped(t) - start) / 0.5)
    x, y, w, h = 690, 110 + (1 - u) * 80, 560, 760
    ctx.save()
    ctx.translate(x + w / 2, y + h / 2)
    ctx.rotate(math.radians(-4 + 3 * u))
    ctx.translate(-w / 2, -h / 2)
    shadow(ctx, 0, 0, w, h, 8, 0.45, 36)
    fill_rrect(ctx, 0, 0, w, h, 8, WHITE)
    paint_image(ctx, image_surface(LOGO, height=44), 40, 36)
    text(ctx, 'Danta-Med', 96, 70, 26, INK)
    text(ctx, 'PDF', w - 40, 70, 22, RED, family=MONO, weight=NORMAL, align='right')
    for i in range(9):  # body lines
        lw = (w - 80) * (0.55 + 0.4 * ((i * 37) % 10) / 10)
        fill_rrect(ctx, 40, 130 + i * 44, lw, 14, 7, rgb('#E6E2D8'))
    # signature draws in
    k = clamp((stepped(t) - start - 0.6) / 0.8)
    ctx.set_source_rgb(*rgb('#1F3BB3'))
    ctx.set_line_width(4)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    steps = int(60 * k)
    for s in range(steps):
        a = s / 60
        px = 60 + a * 300
        py = 600 + math.sin(a * 18) * 22 * (1 - a * 0.5) - a * 20
        if s == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.stroke()
    fill_rrect(ctx, 40, 640, 330, 3, 1, rgb('#BFB9AB'))
    text(ctx, 'Signed by the doctor', 40, 680, 20, MUTED, weight=NORMAL)
    ctx.restore()
    # print button
    bx, by = 1300, 760
    fill_rrect(ctx, bx, by, 220, 76, 38, GREEN)
    text(ctx, 'Print', bx + 110, by + 50, 30, WHITE, align='center')
    return (bx + 110, by + 38)


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    if t < 1.7:  # hook
        fr = Frame(CREAM)
        c = fr.ctx
        text(c, scramble('Talk to your patient.', t, 0.05, 0.55), 160, 470, 120, INK)
        text(c, scramble('Danta writes it down.', t, 0.75, 0.55, seed=4), 160, 620, 120, GREEN_DARK)
    elif t < 5.2:  # pick, record, transcript
        fr = Frame(GREEN_DEEP)
        c = fr.ctx
        mode = 'pick' if ts < 3.25 else 'rec'
        row, rec = phone(c, 230, 70, t, mode, rec_start=3.25)
        if mode == 'pick':
            pos = path(t, [(1.7, (1200, 1000)), (2.35, row), (2.75, row), (3.05, rec)])
            click = (ts - 2.55) if 2.55 <= ts < 2.95 else (ts - 3.15) if ts >= 3.15 else None
            text(c, scramble('One tap to record.', t, 1.75, 0.5), 860, 470, 92, CREAM)
            text(c, scramble('Then just talk to the patient.', t, 2.1, 0.6, seed=5), 860, 560, 52, GREEN, weight=NORMAL)
            cursor(c, *pos, tag='Dr. you', click=click, tag_color=GREEN)
        else:
            bubble(c, 820, 230, 'DOCTOR', 'के समस्या छ', t, 3.55, rgb('#1D4634'), CREAM)
            bubble(c, 1700, 380, 'PATIENT', 'तीन दिनदेखि टाउको दुखेको छ।', t, 4.1, CREAM, INK, align_right=True)
            sticker(c, 'Bolnus. Speak, in Nepali', 820, 640, t, 4.5, 34, INK, CREAM, GREEN)
    elif t < 8.9:  # the note writes itself
        fr = Frame(CREAM)
        c = fr.ctx
        rx_card(c, t, 5.2)
        sticker(c, 'Rx, auto-filled', 1290, 120, t, 5.55, 34, INK, CREAM, GREEN_DARK)
        # progress chip
        p = clamp((ts - 5.3) / 3.1)
        bx, by, bw, bh = 120, 900, 470, 72
        fill_rrect(c, bx, by, bw, bh, 12, GREEN_DEEP)
        fill_rrect(c, bx, by + bh - 8, bw * p, 8, 4, GREEN)
        text(c, 'writing the note' if p < 1 else 'note ready', bx + 26, by + 46, 26, CREAM, family=MONO, weight=NORMAL)
        text(c, f'{int(p * 100)}%', bx + bw - 26, by + 46, 26, CREAM, family=MONO, weight=NORMAL, align='right')
    elif t < 11.2:  # signed PDF, print
        fr = Frame(GREEN_DEEP)
        c = fr.ctx
        btn = pdf(c, t, 8.9)
        sticker(c, 'Signed PDF, ready', 170, 200, t, 9.3, 36, INK, CREAM, GREEN)
        pos = path(t, [(9.4, (1700, 1050)), (10.1, btn), (11.2, btn)])
        cursor(c, *pos, tag='Dr. you', click=(ts - 10.35) if ts >= 10.35 else None, tag_color=GREEN)
        flash(c, t, 10.5, GREEN, 0.25)
    else:  # end card
        fr = Frame(CREAM)
        c = fr.ctx
        paint_image(c, image_surface(LOGO, height=220), W / 2 - 480, 330)
        text(c, scramble('Danta Med', t, 11.2, 0.5), W / 2 - 200, 470, 132, INK)
        text(c, scramble("Nepal's first multilingual clinical AI scribe", t, 11.5, 0.7, seed=2), W / 2 - 200, 540, 34, MUTED, weight=NORMAL)
        sticker(c, 'in use', W / 2 - 200, 600, t, 12.2, 30, INK, CREAM, GREEN)
        text(c, 'Ancoda Labs', W / 2, 980, 26, MUTED, align='center')
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
