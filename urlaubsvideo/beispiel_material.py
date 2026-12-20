#!/usr/bin/env python3
"""Erzeugt Beispielmaterial: gemalte Urlaubsmotive und ein kurzes Lied (120 BPM)."""
import math
import os
import random
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ziel = sys.argv[1] if len(sys.argv) > 1 else "beispiel"
os.makedirs(os.path.join(ziel, "fotos"), exist_ok=True)
random.seed(4)


def verlauf(w, h, oben, unten):
    a = np.linspace(0, 1, h)[:, None, None]
    arr = (1 - a) * np.array(oben) + a * np.array(unten)
    return Image.fromarray(np.repeat(arr, w, axis=1).astype("uint8"))


def palme(d, x, y, s):
    d.line([(x, y), (x + 20 * s, y - 260 * s)], fill=(20, 25, 20), width=int(14 * s))
    kx, ky = x + 20 * s, y - 260 * s
    for ang in range(0, 360, 40):
        r = math.radians(ang)
        d.line([(kx, ky), (kx + 140 * s * math.cos(r), ky + 60 * s * math.sin(r) + 30 * s)],
               fill=(20, 40, 20), width=int(10 * s))


def strand(w, h, himmel, sonne_y, sonne_f):
    img = verlauf(w, h, himmel[0], himmel[1])
    d = ImageDraw.Draw(img)
    d.ellipse([w * .6, sonne_y, w * .6 + 180, sonne_y + 180], fill=sonne_f)
    meer = int(h * .58)
    d.rectangle([0, meer, w, h], fill=(20, 90, 140))
    for i in range(40):
        y = meer + random.randint(5, int(h * .2))
        x = random.randint(0, w)
        d.line([(x, y), (x + random.randint(30, 120), y)], fill=(200, 230, 255), width=2)
    d.polygon([(0, h), (0, h * .78), (w * .5, h * .74), (w, h * .82), (w, h)], fill=(232, 205, 150))
    palme(d, w * .15, h * .85, 1.3)
    return img


def berge(w, h):
    img = verlauf(w, h, (90, 150, 220), (200, 225, 245))
    d = ImageDraw.Draw(img)
    for k, (f, hoehe) in enumerate([((110, 120, 140), .35), ((70, 90, 100), .5), ((40, 80, 50), .68)]):
        pts = [(0, h)]
        for x in range(0, w + 100, 100):
            pts.append((x, h * hoehe + random.randint(-90, 90) + k * 20))
        pts.append((w, h))
        d.polygon(pts, fill=f)
    return img


def stadt(w, h):
    img = verlauf(w, h, (20, 20, 60), (240, 120, 80))
    d = ImageDraw.Draw(img)
    x = 0
    while x < w:
        bw, bh = random.randint(60, 150), random.randint(150, int(h * .6))
        d.rectangle([x, h - bh, x + bw, h], fill=(25, 25, 40))
        for fy in range(h - bh + 15, h - 20, 30):
            for fx in range(x + 10, x + bw - 15, 25):
                if random.random() < .45:
                    d.rectangle([fx, fy, fx + 10, fy + 14], fill=(255, 210, 120))
        x += bw + 8
    return img


def eis(w, h):  # Hochkant-Foto: Eisbecher
    img = verlauf(w, h, (255, 230, 240), (250, 200, 210))
    d = ImageDraw.Draw(img)
    d.polygon([(w * .3, h * .5), (w * .7, h * .5), (w * .5, h * .92)], fill=(210, 160, 90))
    for i, f in enumerate([(250, 250, 240), (240, 120, 150), (120, 70, 40)]):
        d.ellipse([w * .27, h * (.38 - i * .13), w * .73, h * (.55 - i * .13)], fill=f)
    return img


W, H = 2400, 1600
motive = [
    strand(W, H, ((80, 170, 240), (190, 230, 255)), 150, (255, 240, 170)),
    berge(W, H),
    strand(W, H, ((250, 120, 60), (255, 200, 120)), 700, (255, 90, 40)),
    stadt(W, H),
    eis(1200, 1800),
    strand(W, H, ((40, 30, 90), (230, 100, 120)), 800, (255, 150, 80)),
    berge(W, H),
    stadt(W, H),
    strand(W, H, ((60, 190, 230), (220, 245, 255)), 120, (255, 255, 200)),
    eis(1200, 1800),
    berge(W, H),
    strand(W, H, ((255, 140, 50), (255, 220, 150)), 650, (255, 110, 50)),
]
for i, m in enumerate(motive):
    m.filter(ImageFilter.GaussianBlur(1)).save(os.path.join(ziel, "fotos", f"foto_{i + 1:02d}.jpg"), quality=90)

# ---- Lied: 120 BPM, Kick, Snare, Hi-Hat, Bass, Akkorde, Melodie ----
SR, BPM, TAKTE = 44100, 120, 16
schlag = 60 / BPM
n = int(SR * schlag * 4 * TAKTE) + SR * 2
out = np.zeros(n)
t = lambda d: np.arange(int(SR * d)) / SR


def add(sig, start):
    i = int(start * SR)
    out[i:i + len(sig)] += sig[: max(0, n - i)]


def ton(f, d, typ="sin", lauts=.2):
    x = t(d)
    s = np.sin(2 * np.pi * f * x) if typ == "sin" else 2 * ((f * x) % 1) - 1
    hk = np.minimum(1, x / .01) * np.exp(-x * (3 / d))
    return s * hk * lauts


kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-t(.3) * 30)) * t(.3)) * np.exp(-t(.3) * 12) * .9
snare = np.random.default_rng(1).normal(0, 1, len(t(.2))) * np.exp(-t(.2) * 22) * .35
hat = np.random.default_rng(2).normal(0, 1, len(t(.05))) * np.exp(-t(.05) * 80) * .12
akkorde = [[261.6, 329.6, 392.0], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [196.0, 246.9, 293.7]]  # C Am F G
melodie = [659, 784, 880, 784, 659, 587, 523, 587, 659, 659, 587, 523, 440, 523, 587, 523]
for takt in range(TAKTE):
    t0 = takt * 4 * schlag
    ak = akkorde[takt % 4]
    for f in ak:
        add(ton(f, 4 * schlag, "saw", .045), t0)
    for b in range(4):
        add(kick, t0 + b * schlag)
        if b in (1, 3) and takt >= 2:
            add(snare, t0 + b * schlag)
        add(ton(ak[0] / 2, schlag * .9, "sin", .35), t0 + b * schlag)
        for h8 in (0, .5):
            if takt >= 1:
                add(hat, t0 + (b + h8) * schlag)
    if takt >= 4:
        for k in range(4):
            add(ton(melodie[(takt * 4 + k) % 16], schlag * .8, "sin", .16), t0 + k * schlag)

out = out / np.max(np.abs(out)) * .9
with wave.open(os.path.join(ziel, "lied.wav"), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes((out * 32767).astype("<i2").tobytes())
print("Beispielmaterial erzeugt in", ziel)
