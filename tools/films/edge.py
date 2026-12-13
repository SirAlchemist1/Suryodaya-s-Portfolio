"""Preview loop for "Why Mean FPS Hides Deployment Bottlenecks: Latency, Clocks, and Post-Processing in Edge Vision" (Bom and Shahi). Drawn; illustrative samples only."""
import math
import random
import sys

from kit import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 9.0
N = int(SEC * FPS)
PAPER = rgb('#F4F4F1')
INK = rgb('#141414')
MUTED = rgb('#6B6B66')
COBALT = rgb('#2F3FD8')
RED = rgb('#C2361F')
GRID = rgb('#DEDED8')

# illustrative latency samples: a body near 23 ms and a long tail
rng = random.Random(4)
SAMPLES = []
for i in range(900):
    if rng.random() < 0.9:
        v = rng.gauss(23, 3.2)
    else:
        v = 30 + rng.expovariate(1 / 22)
    SAMPLES.append(max(10, min(118, v)))

X0, X1, Y0, Y1 = 220, 1700, 820, 300  # axes: x = latency 0..120 ms, y = count
BINS = 60


def xpos(ms):
    return X0 + (X1 - X0) * ms / 120


for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(PAPER)
    c = fr.ctx
    if t < 1.6:  # the written intro
        write_on(c, 'Mean FPS', 220, 500, 150, INK, (t - 0.05) / 0.5, family=SANS, weight=BOLD)
        write_on(c, 'is not enough.', 220, 660, 150, COBALT, (t - 0.55) / 0.7, family=SANS, weight=BOLD)
    elif t < 6.6:
        n = int(len(SAMPLES) * clamp((ts - 1.6) / 3.4))
        seen = SAMPLES[:max(1, n)]
        counts = [0] * BINS
        for v in seen:
            counts[min(BINS - 1, int(v / 120 * BINS))] += 1
        top = max(30, max(counts))
        # grid and axes
        c.set_source_rgb(*GRID)
        c.set_line_width(1)
        for ms in range(0, 121, 20):
            c.move_to(xpos(ms), Y1 - 20)
            c.line_to(xpos(ms), Y0)
        c.stroke()
        c.set_source_rgb(*INK)
        c.set_line_width(2)
        c.move_to(X0, Y0)
        c.line_to(X1, Y0)
        c.stroke()
        for ms in range(0, 121, 20):
            text(c, f'{ms}', xpos(ms), Y0 + 40, 26, MUTED, family=MONO, weight=NORMAL, align='center')
        text(c, 'frame latency (ms)', X1, Y0 + 90, 26, MUTED, family=MONO, weight=NORMAL, align='right')
        bw = (X1 - X0) / BINS
        for i, k in enumerate(counts):
            if not k:
                continue
            h = (Y0 - Y1) * k / top
            ms = (i + 0.5) * 120 / BINS
            col = RED if ms > 60 else INK
            c.set_source_rgb(*col)
            c.rectangle(X0 + i * bw + 1, Y0 - h, bw - 2, h)
            c.fill()
        mean = sum(seen) / len(seen)
        p99 = sorted(seen)[int(0.99 * (len(seen) - 1))]
        # budget line
        c.set_source_rgb(*RED)
        c.set_line_width(3)
        c.set_dash([12, 8])
        c.move_to(xpos(60), Y1 - 40)
        c.line_to(xpos(60), Y0)
        c.stroke()
        c.set_dash([])
        text(c, 'p99 budget 60 ms', xpos(60) + 14, Y1 - 14, 28, RED, family=MONO, weight=NORMAL)
        # mean line and the calm number
        c.set_source_rgb(*COBALT)
        c.set_line_width(3)
        c.move_to(xpos(mean), Y1 - 40)
        c.line_to(xpos(mean), Y0)
        c.stroke()
        text(c, 'mean', xpos(mean) - 12, Y1 - 14, 28, COBALT, family=MONO, weight=NORMAL, align='right')
        text(c, f'{1000 / mean:.0f}', 220, 200, 120, COBALT)
        text(c, 'mean FPS', 220 + 160, 200, 40, COBALT, weight=NORMAL)
        text(c, f'p99  {p99:.0f} ms', X1, 200, 72, RED if p99 > 60 else INK, align='right')
        sticker(c, 'p99, not mean', 1180, 360, t, 5.2, 40, INK, PAPER, RED)
    else:  # the decision rule across thread counts
        text(c, 'Choose the setting by its p99,', 220, 250, 84, INK)
        text(c, 'not by its mean FPS.', 220, 350, 84, COBALT)
        rows = [('1 thread', 70, False), ('2 threads', 41, True), ('4 threads', 56, True), ('8 threads', 105, False)]
        for i, (label, p, ok) in enumerate(rows):
            y = 470 + i * 110
            if ts < 6.7 + i * 0.25:
                continue
            text(c, label, 220, y + 52, 44, INK, weight=NORMAL)
            w = 900 * p / 120  # bars end before x=1460
            fill_rrect(c, 560, y + 14, w, 52, 6, RED if p > 60 else INK)
            c.set_source_rgb(*RED)
            c.set_line_width(3)
            c.set_dash([10, 7])
            c.move_to(560 + 900 * 60 / 120, y)
            c.line_to(560 + 900 * 60 / 120, y + 80)
            c.stroke()
            c.set_dash([])
            text(c, f'p99 {p} ms', 1700, y + 52, 32, RED if p > 60 else INK, family=MONO, weight=NORMAL, align='right')
        if ts >= 7.9:
            sticker(c, 'budget: p99 under 60 ms', 1150, 330, t, 7.9, 34, INK, PAPER, COBALT)
    text(c, 'Illustration, not the paper\'s data', W - 80, H - 50, 22, MUTED, family=MONO, weight=NORMAL, align='right')
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
