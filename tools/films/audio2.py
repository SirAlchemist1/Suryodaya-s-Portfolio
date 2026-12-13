"""Three different scores: an editorial bed, a kinetic beat, an ambient map drone."""
import json
import sys
import wave

import numpy as np

from audio import SR, add, env, tone, kick, hat, click, key, whoosh, pop, chime


def lowpass(x, a):
    y = np.zeros_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a * (x[i] - acc)
        y[i] = acc
    return y


def scratch(rng, dur):
    """Pen on paper: filtered noise with a stroke rhythm."""
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    band = noise - lowpass(noise, 0.15)
    t = np.arange(n) / SR
    rhythm = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 5.5 * t + np.sin(t * 13)))
    return band * rhythm * 0.35


def marker(rng):
    n = int(0.28 * SR)
    noise = rng.standard_normal(n)
    return (noise - lowpass(noise, 0.25)) * np.sin(np.pi * np.arange(n) / n) * 0.8


def burst(rng):
    out = np.zeros(int(0.4 * SR))
    for k in range(14):
        add(out, k * 0.022 + rng.uniform(0, 0.01), click(rng), 0.5)
    return out


def ping(freq):
    return tone(freq, 1.2, 0.5) * 0.6 + tone(freq * 2.01, 1.2, 0.3) * 0.2


def water(rng, dur):
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    lp = lowpass(noise, 0.06)
    t = np.arange(n) / SR
    return lp * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)) * 2.2


def render(spec, path):
    rng = np.random.default_rng(spec.get('seed', 1))
    dur = spec['duration']
    music = np.zeros(int(dur * SR))
    fx = np.zeros_like(music)
    mode = spec['mode']
    root = spec['root']
    drop = spec['drop']
    if mode == 'bed':  # editorial: warm chords, no drums
        chords = [[1, 1.26, 1.5, 2], [0.84, 1.0, 1.26, 1.68], [0.75, 0.94, 1.12, 1.5], [0.89, 1.12, 1.33, 1.78]]
        bar = 2.4
        tb, k = 0.0, 0
        while tb < dur:
            for r in chords[k % 4]:
                add(music, tb, tone(root * r, bar + 1.2, bar, 'saw'), 0.035)
            k += 1
            tb += bar
    elif mode == 'beat':  # kinetic: a pulse with hats
        beat = 60 / spec['bpm']
        tb = 0.0
        while tb < dur - 0.4:
            add(music, tb, kick(), 0.6)
            add(music, tb + beat / 2, hat(rng), 0.4)
            add(music, tb + beat / 4, hat(rng), 0.15)
            tb += beat
        bar = beat * 4
        tb, k = 0.0, 0
        chords = [[1, 1.19, 1.5], [0.79, 0.94, 1.19], [0.89, 1.06, 1.33], [0.75, 0.89, 1.12]]
        while tb < dur:
            for r in chords[k % 4]:
                add(music, tb, tone(root * r, bar, bar * 0.6, 'saw'), 0.04)
            k += 1
            tb += bar
    else:  # ambient: a low drone that opens up
        n = len(music)
        t = np.arange(n) / SR
        drone = sum(np.sin(2 * np.pi * root * m * t + np.sin(t * 0.3 * m)) / m for m in (1, 1.5, 2, 3))
        swell = np.clip(t / 3.0, 0, 1)
        music += drone * swell * 0.06
        for a, b in spec.get('water', []):
            add(fx, a, water(rng, b - a), 0.12)
    # the logo: a low hit and a bright chord
    add(music, drop, kick(), 0.9)
    add(music, drop, tone(root / 2, 3.0, 1.4), 0.45)
    for r in (2, 2.52, 3):
        add(music, drop, tone(root * r, 3.0, 1.2), 0.1)
    for a, b in spec.get('scratch', []):
        add(fx, a, scratch(rng, b - a), 0.5)
    for m in spec.get('markers', []):
        add(fx, m, marker(rng), 0.6)
    for a, b in spec.get('typing', []):
        tt = a
        while tt < b:
            add(fx, tt, key(rng), 0.3)
            tt += rng.uniform(0.05, 0.1)
    for c in spec.get('ticks', []):
        add(fx, c, click(rng), 0.6)
    for c in spec.get('bursts', []):
        add(fx, c, burst(rng), 0.5)
    for c in spec.get('pops', []):
        add(fx, c, pop(), 0.45)
    for i, c in enumerate(spec.get('pings', [])):
        add(fx, c, ping([523.25, 587.33, 659.25, 783.99][i % 4]), 0.18)
    for c in spec.get('whooshes', []):
        add(fx, c - 0.15, whoosh(rng), 0.3)
    mix = music + fx
    tail = int(0.7 * SR)
    mix[-tail:] *= np.linspace(1, 0, tail)
    mix = np.tanh(mix * 1.2) / np.tanh(1.2)
    data = (np.stack([mix, mix], 1) / max(1e-6, np.abs(mix).max()) * 0.8 * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


if __name__ == '__main__':
    render(json.loads(sys.argv[1]), sys.argv[2])
