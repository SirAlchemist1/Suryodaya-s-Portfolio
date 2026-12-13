"""Preview loop for the PRI inception report. A summary of the report's scope, drawn as a policy memo."""
import sys

from kit import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 12.0
N = int(SEC * FPS)
PAPER = rgb('#F4F4F1')
INK = rgb('#141414')
MUTED = rgb('#6B6B66')
COBALT = rgb('#2F3FD8')
RED = rgb('#C2361F')
RULE = rgb('#D8D8D2')

STEPS = [
    ('Desk review', 'AI Policy 2082, Digital Nepal Framework 2.0, budget speech, laws'),
    ('Key informant interviews', 'ministries, regulators, AI firms, universities'),
    ('Focus groups', 'officials and practitioners who deliver services'),
    ('Case studies', 'Bangladesh, India, Singapore'),
    ('Use cases', 'tied to the Nagarik App and national ID'),
]
PILLARS = ['Governance and law', 'Data and infrastructure', 'Skills and literacy',
           'Procurement and budget', 'Nepali-language AI']

for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(PAPER)
    c = fr.ctx
    text(c, 'Policy Research Institute, Government of Nepal  /  inception report', 120, 90, 24, MUTED, family=MONO, weight=NORMAL)
    if t < 2.6:
        write_on(c, 'AI in public service', 120, 470, 120, INK, (t - 0.1) / 0.9, family=SANS, weight=BOLD)
        write_on(c, 'delivery, Nepal.', 120, 620, 120, COBALT, (t - 0.9) / 0.9, family=SANS, weight=BOLD)
        typed(c, 'Not whether to use AI. Where, how, and under what rules.', 120, 760, 40, INK, t, 1.6, cps=40)
    elif t < 5.4:
        text(c, 'Where Nepal starts', 120, 260, 72, INK)
        for i, (big, small, src) in enumerate([
            ('106', 'of 195', 'Government AI Readiness Index 2025, Oxford Insights'),
            ('107', 'of 127', 'Network Readiness Index 2025'),
        ]):
            if ts < 2.8 + i * 0.6:
                continue
            x = 120 + i * 860
            text(c, big, x, 560, 240, RED if i == 0 else INK)
            font(c, 240); w = advance(c, big); text(c, small, x + w + 24, 560, 56, MUTED, weight=NORMAL)
            text(c, src, x, 640, 26, MUTED, family=MONO, weight=NORMAL)
        if ts >= 4.2:
            sticker(c, 'policy exists, practice lags', 1150, 820, t, 4.2, 34, INK, PAPER, COBALT)
    elif t < 9.0:
        text(c, 'How the study works', 120, 230, 72, INK)
        for i, (head, sub) in enumerate(STEPS):
            start = 5.6 + i * 0.55
            if ts < start:
                continue
            y = 330 + i * 130
            c.set_source_rgb(*RULE)
            c.set_line_width(2)
            c.move_to(120, y)
            c.line_to(1800, y)
            c.stroke()
            text(c, f'{i + 1}', 120, y + 80, 48, COBALT, family=MONO, weight=NORMAL)
            text(c, head, 220, y + 80, 48, INK)
            text(c, sub, 1000, y + 78, 30, MUTED, weight=NORMAL)
    else:
        text(c, 'What it looks at', 120, 230, 72, INK)
        for i, p in enumerate(PILLARS):
            start = 9.2 + i * 0.3
            if ts < start:
                continue
            x = 120 + (i % 3) * 580
            y = 330 + (i // 3) * 220
            stroke_rrect(c, x, y, 540, 170, 10, INK, width=3)
            text(c, p, x + 36, y + 102, 40, INK)
        if ts >= 11.0:
            text(c, 'Goal: adoption in real services, not only an assessment.', 120, 900, 40, COBALT)
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
