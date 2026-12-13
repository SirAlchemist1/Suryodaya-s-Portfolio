"""Danta Med, editorial manifesto: a proof page, a doctor's handwriting, a pen that argues."""
import math
import sys

from kit import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 15.0
N = int(SEC * FPS)
PAPER = rgb('#F5F0E4')
INK = rgb('#1A1F1B')
MUTED = rgb('#6B6A60')
GREEN = rgb('#17AC49')
GREEN_DARK = rgb('#048C3E')
GREEN_DEEP = rgb('#0B2A1E')
PEN = rgb('#1F4FD1')  # the editor's blue pen
RED = rgb('#D64545')
CREAM = rgb('#FAF6EE')
WHITE = (1, 1, 1)
LOGO = '/tmp/films/assets/danta.png'
KALAM_DEVA = '/root/.fonts/KalamDeva.ttf'

NOTE = ['Pt c/o headache x 3 days', 'worse in evening, no fever', 'Adv: rest, fluids, r/v 1 wk']


def slip(c, x, y, t, start):
    """A prescription slip with a doctor's note writing on, line by line."""
    w, h = 820, 520
    c.save()
    c.translate(x + w / 2, y + h / 2)
    c.rotate(math.radians(-2.5))
    c.translate(-w / 2, -h / 2)
    shadow(c, 0, 0, w, h, 4, 0.22, 24)
    fill_rrect(c, 0, 0, w, h, 4, WHITE)
    c.set_source_rgba(*rgb('#9CC9F0'), 0.6)
    c.set_line_width(1.2)
    for i in range(6):
        c.move_to(40, 150 + i * 62)
        c.line_to(w - 40, 150 + i * 62)
    c.stroke()
    text(c, 'Rx', 40, 110, 64, rgb('#9B1C1C'), family=SERIF, weight=BOLD)
    text(c, 'OPD slip', w - 40, 96, 22, MUTED, family=MONO, weight=NORMAL, align='right')
    for i, line in enumerate(NOTE):
        p = clamp((t - start - i * 0.8) / 0.75)
        write_on(c, line, 60, 196 + i * 62, 50, rgb('#1E2B6B'), p, nib=rgb('#1E2B6B'))
    c.restore()


def phone(c, x, y, t, rec_start):
    w, h = 440, 880
    shadow(c, x, y, w, h, 60, 0.4, 34)
    fill_rrect(c, x, y, w, h, 60, rgb('#0E1512'))
    sx, sy, sw, sh = x + 15, y + 15, w - 30, h - 30
    fill_rrect(c, sx, sy, sw, sh, 47, CREAM)
    fill_rrect(c, x + w / 2 - 64, y + 32, 128, 34, 17, rgb('#0E1512'))
    paint_image(c, image_surface(LOGO, height=42), sx + 30, sy + 84)
    text(c, 'Danta-Med', sx + 86, sy + 116, 28, INK)
    text(c, 'Test patient 5', sx + 30, sy + 190, 28, INK)
    fill_rrect(c, sx + 30, sy + 214, 170, 38, 19, rgb('#FBE3E3'))
    c.set_source_rgb(*RED)
    c.new_path()
    c.arc(sx + 52, sy + 233, 7, 0, 2 * math.pi)
    c.fill()
    text(c, 'RECORDING', sx + 68, sy + 241, 19, RED)
    ts = stepped(t)
    secs = max(0, ts - rec_start) * 3.1
    text(c, f'{int(secs // 60):02d}:{int(secs % 60):02d}', sx + sw / 2, sy + 400, 88, INK, align='center')
    for i in range(21):
        amp = 0.25 + 0.75 * abs(math.sin(i * 1.7 + ts * 9) * math.cos(i * 0.6 - ts * 5))
        bh = 16 + 140 * amp
        fill_rrect(c, sx + 50 + i * 15.5, sy + 560 - bh / 2, 8, bh, 4, RED)
    for i, (label, col) in enumerate([('Pause', GREEN_DARK), ('Stop', RED)]):
        cx = sx + sw / 2 - 76 + i * 152
        c.set_source_rgb(*col)
        c.new_path()
        c.arc(cx, sy + sh - 140, 46, 0, 2 * math.pi)
        c.fill()
        text(c, label, cx, sy + sh - 64, 21, INK, align='center')


def bubble(c, x, y, who, line, t, start, bg, ink, right=False):
    if t < start:
        return
    w = deva_width(line, 40) + 64
    bx = x - w if right else x
    k = ease_out((stepped(t) - start) / 0.3)
    by = y + (1 - k) * 24
    fill_rrect(c, bx, by, w, 124, 28, bg)
    text(c, who, bx + 32, by + 40, 19, ink, family=MONO, weight=NORMAL)
    deva_write_on(c, line, bx + 32, by + 96, 40, ink, clamp((stepped(t) - start) / 0.9), DEVA_FILE)


def note_card(c, t, start):
    x, y, w, h = 980, 200, 760, 700
    shadow(c, x, y, w, h, 18, 0.2, 28)
    fill_rrect(c, x, y, w, h, 18, WHITE)
    paint_image(c, image_surface(LOGO, height=50), x + 44, y + 40)
    text(c, 'Consult note', x + 112, y + 80, 36, INK)
    fields = [('Complaint', 'Headache for three days'), ('History', 'Worse in the evening, no fever'), ('Spoken in', 'Nepali'), ('Plan', 'Rest, fluids, review in one week')]
    for i, (a, b) in enumerate(fields):
        fy = y + 170 + i * 118
        text(c, a, x + 44, fy, 21, MUTED, family=MONO, weight=NORMAL)
        fill_rrect(c, x + 44, fy + 16, w - 88, 66, 12, rgb('#F6F3EA'))
        typed(c, b, x + 66, fy + 61, 30, INK, t, start + 0.3 + i * 0.5, cps=40, family=SANS, weight=NORMAL, caret=GREEN)
    # signature
    k = clamp((stepped(t) - start - 2.7) / 0.9)
    c.new_path()
    c.set_source_rgb(*PEN)
    c.set_line_width(4)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    for s in range(int(60 * k)):
        a = s / 60
        px = x + 60 + a * 300
        py = y + h - 70 + math.sin(a * 18) * 20 * (1 - a * 0.5) - a * 16
        c.line_to(px, py) if s else c.move_to(px, py)
    c.stroke()
    return x, y, w, h


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(PAPER)
    c = fr.ctx
    if t < 3.4:  # the doctor's handwriting writes on
        proof_page(c, PAPER, GREEN, INK)
        slip(c, 250, 230, t, 0.1)
        typed(c, 'Today, a consult', 1180, 470, 52, INK, t, 0.3, cps=30, caret=PEN)
        typed(c, 'ends in handwriting.', 1180, 540, 52, INK, t, 1.1, cps=30, caret=PEN)
        if ts >= 2.2:
            pen_ring(c, word_box(c, 'ends in handwriting.', 'handwriting', 1180, 540, 52, SERIF), (ts - 2.2) / 0.5, PEN, seed=2)
    elif t < 6.2:  # the turn
        proof_page(c, PAPER, GREEN, INK)
        l1, l2 = 'Less writing.', 'More listening.'
        typed(c, l1, 300, 470, 150, INK, t, 3.45, cps=20, caret=PEN)
        typed(c, l2, 300, 680, 150, INK, t, 4.35, cps=20, caret=PEN)
        if ts >= 4.15:
            pen_strike(c, word_box(c, l1, 'writing', 300, 470, 150, SERIF), (ts - 4.15) / 0.3, PEN, width=10, seed=1)
        if ts >= 5.25:
            pen_ring(c, word_box(c, l2, 'listening', 300, 680, 150, SERIF), (ts - 5.25) / 0.5, PEN, width=8, seed=4)
    elif t < 9.2:  # speak in Nepali
        proof_page(c, PAPER, GREEN, INK)
        phone(c, 210, 100, t, 6.2)
        bubble(c, 760, 220, 'DOCTOR', 'के समस्या छ', t, 6.5, GREEN_DEEP, CREAM)
        bubble(c, 1700, 390, 'PATIENT', 'तीन दिनदेखि टाउको दुखेको छ।', t, 7.1, WHITE, INK, right=True)
        cap = 'Bolnus. Speak in Nepali.'
        typed(c, cap, 760, 760, 72, INK, t, 7.6, cps=26, caret=PEN)
        if ts >= 8.55:
            pen_ring(c, word_box(c, cap, 'Nepali', 760, 760, 72, SERIF), (ts - 8.55) / 0.45, PEN, seed=6)
    elif t < 12.85:  # Danta writes the note, the doctor signs
        proof_page(c, PAPER, GREEN, INK)
        note_card(c, t, 9.2)
        typed(c, 'Danta writes', 200, 450, 96, INK, t, 9.3, cps=22, caret=PEN)
        typed(c, 'the note.', 200, 560, 96, GREEN_DARK, t, 9.9, cps=22, caret=PEN)
        typed(c, 'The doctor signs it.', 200, 700, 52, MUTED, t, 11.3, cps=30, caret=PEN)
    else:  # end card on the Danta field
        fr = Frame(GREEN_DEEP)
        c = fr.ctx
        paint_image(c, image_surface(LOGO, height=200), W / 2 - 470, 340)
        write_on(c, 'Danta Med', W / 2 - 220, 470, 140, CREAM, (t - 12.9) / 0.7, family=SANS, weight=BOLD)
        typed(c, "Nepal's first multilingual clinical AI scribe.", W / 2 - 220, 545, 36, rgb('#B9D8C4'), t, 13.4, cps=60, family=SANS, weight=NORMAL)
        text(c, 'danta-med.ancodalabs.com', W / 2, 990, 26, rgb('#B9D8C4'), family=MONO, weight=NORMAL, align='center')
    pixel_wipe(c, t, 12.5, GREEN, seed=3)
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
