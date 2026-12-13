"""
Ancoda Atlas, a drawn map film. No screenshots: Nepal from Natural Earth (public domain) as a
dot field, the river drawn downstream, district names written on, the desk's real headline,
and the same headline in other languages. Facts from profile.ts and the flood desk.
"""
import json
import math
import sys

import numpy as np
from matplotlib.path import Path as MPath

from kit import *  # noqa: F401,F403

OUT = sys.argv[1]
SEC = 15.0
N = int(SEC * FPS)
NIGHT = rgb('#070D12')
NIGHT_2 = rgb('#0E1820')
LINE = rgb('#22323D')
MINT = rgb('#7FD0B0')
SNOW = rgb('#E8F1F5')
RED = rgb('#FF5A5F')
AMBER = rgb('#F2B544')
MUTED = rgb('#8197A3')
WHITE = (1, 1, 1)
LOGO = '/home/claude/siralchemist1/suryodaya-s-portfolio/public/logos/atlas.png'
LAT_SCALE = math.cos(math.radians(28.2))

geo = json.load(open('/tmp/films/assets/nepal.json'))
ring = np.array(geo['NepalOfficial'][0][0])  # lon, lat: traced from the Survey Department's official political map
poly = MPath(ring)

# the dot lattice inside Nepal, with a north-south position (a stand-in for altitude)
STEP = 0.025
lons = np.arange(80.0, 88.3, STEP)
lats = np.arange(26.3, 30.5, STEP)
LL = np.array([(x, y) for y in lats for x in lons])
inside = poly.contains_points(LL)
P = LL[inside]
north = np.zeros(len(P))
for x in np.unique(P[:, 0]):
    m = P[:, 0] == x
    lo, hi = P[m, 1].min(), P[m, 1].max()
    north[m] = (P[m, 1] - lo) / max(1e-6, hi - lo)
north = north ** 1.6

DISTRICTS = {  # approximate centres (lon, lat); worst = the desk's "took the worst of it"
    'Rasuwa': ((85.30, 28.12), 'worst'),
    'Nuwakot': ((85.20, 27.93), 'worst'),
    'Dhading': ((84.92, 27.88), 'worst'),
    'Gorkha': ((84.70, 28.25), 'affected'),
    'Tanahun': ((84.25, 27.95), 'affected'),
    'Chitwan': ((84.45, 27.55), 'affected'),
    'Nawalparasi East': ((84.05, 27.62), 'affected'),
}
RIVER = [(85.38, 28.27), (85.34, 28.16), (85.27, 28.04), (85.18, 27.97), (85.14, 27.91), (85.03, 27.85),
         (84.90, 27.81), (84.78, 27.79), (84.62, 27.83), (84.52, 27.79), (84.43, 27.73), (84.41, 27.67),
         (84.22, 27.56), (83.96, 27.45)]
KATHMANDU = (85.32, 27.71)

# heat: a flood corridor along the river; it warms up as the drawn river reaches it
R = np.array(RIVER)
seg_len = np.hypot(np.diff(R[:, 0]) * LAT_SCALE, np.diff(R[:, 1]))
seg_pos = np.concatenate([[0], np.cumsum(seg_len)]) / seg_len.sum()
best_d = np.full(len(P), 9.0)
best_s = np.zeros(len(P))
for i in range(len(R) - 1):
    a, b = R[i], R[i + 1]
    ab = np.array([(b[0] - a[0]) * LAT_SCALE, b[1] - a[1]])
    ap = np.stack([(P[:, 0] - a[0]) * LAT_SCALE, P[:, 1] - a[1]], axis=1)
    u = np.clip((ap @ ab) / (ab @ ab), 0, 1)
    d = np.hypot(ap[:, 0] - u * ab[0], ap[:, 1] - u * ab[1])
    m = d < best_d
    best_d[m] = d[m]
    best_s[m] = seg_pos[i] + u[m] * (seg_pos[i + 1] - seg_pos[i])
WORST_END = seg_pos[7]  # Rasuwa .. Benighat: the stretch the desk says took the worst of it
heat = np.clip(1 - best_d / 0.16, 0, 1) ** 1.3
worst = best_s <= WORST_END
ARRIVE = 5.0 + best_s * 1.6  # same clock as the drawn river


def camera(t):
    full = (84.12, 28.36, 205.0)
    near = (84.72, 27.86, 980.0)
    if t < 4.2:
        return full
    u = ease_io((t - 4.2) / 1.9)
    k = full[2] * (near[2] / full[2]) ** u  # zoom in log space
    return (lerp(full[0], near[0], u), lerp(full[1], near[1], u), k + (t - 6.1) * 6 * (t > 6.1))


def proj(cam, lon, lat):
    cx, cy, k = cam
    return (W / 2 + (lon - cx) * LAT_SCALE * k, H / 2 - (lat - cy) * k)


def draw_map(c, t, dim=1.0):
    cam = camera(t)
    ts = stepped(t)
    cx, cy, k = cam
    X = W / 2 + (P[:, 0] - cx) * LAT_SCALE * k
    Y = H / 2 - (P[:, 1] - cy) * k
    vis = (X > -20) & (X < W + 20) & (Y > -20) & (Y < H + 20)
    # dots appear from the snowline south, 3.0 .. 4.0 s
    appear = 3.0 + (1 - north) * 0.9
    vis &= ts >= appear
    spacing = STEP * k
    r_max = max(0.8, min(spacing * 0.36, 6.5))
    lit = heat * np.clip((ts - ARRIVE) / 0.5, 0, 1)
    level = np.clip((north * 5).astype(int), 0, 4)
    flood = vis & (lit > 0.08)
    cool = vis & ~flood
    for lv in range(5):
        m = cool & (level == lv)
        if not m.any():
            continue
        c.set_source_rgba(*SNOW, (0.16 + 0.15 * lv) * dim)
        r = r_max * (0.5 + 0.1 * lv)
        for x, y in zip(X[m], Y[m]):
            c.new_sub_path()
            c.arc(x, y, r, 0, 2 * math.pi)
        c.fill()
    for col, sel in ((AMBER, ~worst), (RED, worst)):
        for q in range(4):
            lo, hi = q / 4, (q + 1) / 4
            m = flood & sel & (lit > lo) & (lit <= hi + 1e-9)
            if not m.any():
                continue
            c.set_source_rgba(*col, (0.35 + 0.6 * hi) * dim)
            r = r_max * (0.55 + 0.45 * hi)
            for x, y in zip(X[m], Y[m]):
                c.new_sub_path()
                c.arc(x, y, r, 0, 2 * math.pi)
            c.fill()
    # border draws itself, 2.6 .. 3.6 s
    bp = clamp((ts - 2.6) / 1.0)
    if bp > 0:
        pts = [proj(cam, x, y) for x, y in ring]
        n = int(len(pts) * bp)
        c.new_path()
        c.set_source_rgba(*MINT, 0.85 * dim)
        c.set_line_width(2.2)
        for i, (x, y) in enumerate(pts[:n]):
            c.line_to(x, y) if i else c.move_to(x, y)
        c.stroke()
    return cam


def draw_river(c, cam, t, dim=1.0):
    ts = stepped(t)
    p = clamp((ts - 5.0) / 1.6)
    if p <= 0:
        return
    pts = [proj(cam, x, y) for x, y in RIVER]
    seg = np.cumsum([0] + [math.dist(a, b) for a, b in zip(pts, pts[1:])])
    total = seg[-1] * p

    def walk():
        c.new_path()
        c.move_to(*pts[0])
        for i in range(1, len(pts)):
            if seg[i] <= total:
                c.line_to(*pts[i])
            else:
                u = (total - seg[i - 1]) / (seg[i] - seg[i - 1])
                c.line_to(*lerp2(pts[i - 1], pts[i], u))
                break

    for width, alpha in ((22, 0.10), (12, 0.18), (5, 0.9)):
        walk()
        c.set_source_rgba(*rgb('#6EC6FF'), alpha * dim)
        c.set_line_width(width)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.stroke()
    # water moving downstream once drawn
    if p >= 1:
        for j in range(18):
            d = ((ts * 140 + j * seg[-1] / 18) % seg[-1])
            i = int(np.searchsorted(seg, d))
            i = max(1, min(i, len(pts) - 1))
            u = (d - seg[i - 1]) / max(1e-6, seg[i] - seg[i - 1])
            x, y = lerp2(pts[i - 1], pts[i], u)
            c.new_path()
            c.set_source_rgba(1, 1, 1, 0.85 * dim)
            c.arc(x, y, 3.2, 0, 2 * math.pi)
            c.fill()
    # source label
    sx, sy = pts[0]
    write_on(c, 'Bhotekoshi', sx + 18, sy - 14, 26, rgb('#9FD8FF'), (ts - 5.0) / 0.5, family=MONO)


def labels(c, cam, t, dim=1.0):
    ts = stepped(t)
    order = ['Rasuwa', 'Nuwakot', 'Dhading', 'Gorkha', 'Tanahun', 'Chitwan', 'Nawalparasi East']
    for i, name in enumerate(order):
        (x, y), kind = DISTRICTS[name]
        t0 = 5.3 + i * 0.22
        if ts < t0:
            continue
        px, py = proj(cam, x, y)
        col = RED if kind == 'worst' else AMBER
        c.new_path()
        c.set_source_rgba(*col, dim)
        c.arc(px, py, 7, 0, 2 * math.pi)
        c.fill()
        write_on(c, name, px + 14, py - 12, 28 if kind == 'worst' else 24, WHITE if kind == 'worst' else rgb('#F6E2B8'), (ts - t0) / 0.4, family=SANS, weight=BOLD)
    if ts >= 4.4:
        px, py = proj(cam, *KATHMANDU)
        c.new_path()
        c.set_source_rgba(*SNOW, 0.9 * dim)
        c.rectangle(px - 5, py - 5, 10, 10)
        c.fill()
        write_on(c, 'Kathmandu', px + 14, py + 26, 22, MUTED, (ts - 4.4) / 0.4, family=MONO)


def news_card(c, x, y, w, kicker, lines, foot, t, start, icon=None):
    if t < start:
        return
    k = ease_out((stepped(t) - start) / 0.35)
    x += (1 - k) * 80
    h = 66 + len(lines) * 50 + (52 if foot else 18)
    c.save()
    c.push_group()
    shadow(c, x, y, w, h, 16, 0.6, 30)
    fill_rrect(c, x, y, w, h, 16, NIGHT_2)
    stroke_rrect(c, x, y, w, h, 16, LINE, 2)
    fill_rrect(c, x, y + 16, 5, h - 32, 2, MINT)
    text(c, kicker, x + 34, y + 46, 20, MINT, family=MONO, weight=NORMAL)
    for i, line in enumerate(lines):
        text(c, line, x + 34, y + 96 + i * 50, 34, WHITE)
    if foot:
        text(c, foot, x + 34, y + h - 26, 20, MUTED, weight=NORMAL)
    c.pop_group_to_source()
    c.paint_with_alpha(k)
    c.restore()


HEADLINES = [
    ('en', 'DNA matches identify 13 missing flood victims'),
    ('ne', 'डीएनए मिलानले बाढीमा बेपत्ता १३ जनाको पहिचान'),
    ('es', 'El ADN identifica a 13 víctimas desaparecidas'),
    ('hi', 'डीएनए मिलान से बाढ़ में लापता १३ लोगों की पहचान'),
    ('fr', "L'ADN identifie 13 victimes disparues"),
    ('de', 'DNA identifiziert 13 vermisste Flutopfer'),
]

for f in range(N):
    t = f / FPS
    ts = stepped(t)
    fr = Frame(NIGHT)
    c = fr.ctx
    if t < 2.6:  # the writing intro
        typed(c, 'BHOTEKOSHI FLOOD DESK  /  ATLAS.ANCODALABS.COM', 160, 330, 26, MINT, t, 0.05, cps=60, family=MONO, caret=MINT)
        write_on(c, '17,000+ people', 160, 520, 150, MINT, (t - 0.5) / 0.8, family=SANS, weight=BOLD)
        write_on(c, 'used Atlas during the flood.', 160, 660, 96, WHITE, (t - 1.3) / 0.9, family=SANS, weight=NORMAL)
    elif t < 13.0:
        dim = 1.0 if t < 7.4 else 0.55
        cam = draw_map(c, t, dim)
        draw_river(c, cam, t, dim)
        labels(c, cam, t, dim)
        if 6.4 <= t < 7.4:
            typed(c, 'Rasuwa, Nuwakot and Dhading took the worst of it.', 120, 1000, 34, WHITE, t, 6.4, cps=70, family=SANS, weight=NORMAL, caret=MINT)
        if t < 4.4:
            text(c, 'NEPAL', 160, 150, 22, MUTED, family=MONO, weight=NORMAL)
        if 7.4 <= t < 11.0:  # what the desk gathers
            news_card(c, 1080, 150, 720, 'NEWS  /  LINKED TO THE OUTLET', ['DNA matches identify 13 missing', 'Bhotekoshi flood victims'], 'Headlines only, from 16 reports', t, 7.5)
            news_card(c, 1080, 450, 720, 'FROM THE GROUND', ['Photos from people there,', 'pinned to the map'], None, t, 8.3)
            news_card(c, 1080, 680, 720, 'GAUGES', ['DHM and BIPAD river gauges'], 'Station photographs, not live cameras', t, 9.1)
            sticker(c, 'one desk, one flood', 140, 120, t, 9.8, 30, WHITE, NIGHT, MINT)
        if t >= 11.0:  # 100+ languages
            fill_rrect(c, 0, 0, W, H, 0, NIGHT, 0.55)
            i = min(len(HEADLINES) - 1, int((ts - 11.0) / 0.32))
            lang, line = HEADLINES[i]
            text(c, lang.upper(), 160, 430, 30, MINT, family=MONO, weight=NORMAL)
            if lang in ('ne', 'hi'):
                deva_text(c, line, 160, 560, 70, WHITE)
            else:
                text(c, line, 160, 560, 70, WHITE)
            sticker(c, '100+ languages', 160, 640, t, 11.25, 34, WHITE, NIGHT, MINT)
    else:  # end card
        surf = image_surface(LOGO, height=190)
        paint_image(c, surf, W / 2 - surf.get_width() / 2, 270)
        font(c, 70, SANS, NORMAL)
        q = 'What needs attention today?'
        write_on(c, q, W / 2 - advance(c, q) / 2, 610, 70, WHITE, (t - 13.2) / 0.9, family=SANS, weight=NORMAL)
        text(c, 'atlas.ancodalabs.com  /  open source', W / 2, 700, 28, MINT, family=MONO, weight=NORMAL, align='center')
        text(c, 'An alert is a reason to check DHM, NDRRMA or the National Seismological Centre.', W / 2, 990, 22, MUTED, weight=NORMAL, align='center')
    fr.save(f'{OUT}/f{f:04d}.png')
print('frames', N)
