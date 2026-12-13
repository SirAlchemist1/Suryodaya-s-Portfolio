"""Synthesised score and UI sounds for the launch films (no samples, no licences needed)."""
import json
import sys
import wave

import numpy as np

SR = 48000


def env(n, a=0.002, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)


def add(buf, start, sig, gain=1.0):
    i = int(start * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i] * gain


def tone(freq, dur, d=0.4, kind='sine'):
    n = int(dur * SR)
    t = np.arange(n) / SR
    if kind == 'sine':
        s = np.sin(2 * np.pi * freq * t)
    else:  # soft saw for the pad, a few partials
        s = sum(np.sin(2 * np.pi * freq * k * t) / k for k in range(1, 6))
    return s * env(n, 0.01, d)


def kick():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.12)


def hat(rng):
    n = int(0.05 * SR)
    return rng.standard_normal(n) * env(n, 0.0005, 0.012) * 0.5


def click(rng):
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * 2400 * t) * 0.6 + rng.standard_normal(n) * 0.4) * env(n, 0.0003, 0.006)


def key(rng):
    n = int(0.025 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * rng.uniform(1600, 2200) * t) * 0.3 + rng.standard_normal(n) * 0.5) * env(n, 0.0003, 0.004)


def whoosh(rng, dur=0.35):
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    # sweep a one-pole low-pass up then down
    out = np.zeros(n)
    y = 0.0
    for i in range(n):
        u = i / n
        a = 0.02 + 0.35 * np.sin(np.pi * u)
        y += a * (noise[i] - y)
        out[i] = y
    return out * np.sin(np.pi * np.arange(n) / n) * 1.4


def pop():
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    f = 900 * np.exp(-t * 18) + 200
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.05)


def chime(base):
    return tone(base, 0.8, 0.35) + tone(base * 1.5, 0.8, 0.3) * 0.6 + tone(base * 2, 0.8, 0.25) * 0.3


def render(spec, path):
    rng = np.random.default_rng(spec.get('seed', 1))
    dur = spec['duration']
    music = np.zeros(int(dur * SR))
    fx = np.zeros_like(music)
    bpm = spec.get('bpm', 112)
    beat = 60 / bpm
    root = spec.get('root', 110.0)
    drop = spec['drop']
    chords = [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [0.75, 0.94, 1.12], [0.84, 1.0, 1.26]]
    # pad: one chord per bar, quiet before the drop
    bar = beat * 4
    k = 0
    tb = 0.0
    while tb < dur:
        ch = chords[k % 4]
        for r in ch:
            add(music, tb, tone(root * r, bar + 0.4, bar * 0.8, 'saw'), 0.05 if tb < drop else 0.08)
        k += 1
        tb += bar
    # pulse: kick on beats, hats on off-beats, from the first cut on
    tb = spec['cuts'][0]
    while tb < dur - 0.6:
        add(music, tb, kick(), 0.55 if tb < drop else 0.7)
        add(music, tb + beat / 2, hat(rng), 0.35)
        tb += beat
    # the drop on the logo: low hit and a bright chord
    add(music, drop, kick(), 1.0)
    add(music, drop, tone(root / 2, 2.5, 1.2), 0.5)
    for r in [2, 2.5, 3]:
        add(music, drop, tone(root * r, 2.5, 1.0), 0.12)
    # UI sounds
    for c in spec['cuts']:
        add(fx, c - 0.18, whoosh(rng), 0.35)
    for c in spec['clicks']:
        add(fx, c, click(rng), 0.9)
    for s in spec['stickers']:
        add(fx, s, pop(), 0.5)
    for a, b in spec.get('typing', []):
        tt = a
        while tt < b:
            add(fx, tt, key(rng), 0.45)
            tt += rng.uniform(0.045, 0.09)
    for c in spec.get('chimes', []):
        add(fx, c, chime(660), 0.25)
    mix = music * 0.8 + fx
    # fade the tail, soft clip
    tail = int(0.6 * SR)
    mix[-tail:] *= np.linspace(1, 0, tail)
    mix = np.tanh(mix * 1.2) / np.tanh(1.2)
    stereo = np.stack([mix, mix], axis=1)
    data = (stereo / max(1e-6, np.abs(stereo).max()) * 0.8 * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


if __name__ == '__main__':
    render(json.loads(sys.argv[1]), sys.argv[2])
