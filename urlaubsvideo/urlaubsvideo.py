#!/usr/bin/env python3
"""Urlaubsvideo: Fotos im Takt eines Liedes zu einem Video schneiden.

Aufruf:
    python3 urlaubsvideo.py FOTO_ORDNER LIED.mp3 [-o video.mp4] [--hochkant] [--titel "Mallorca 2026"]

Ablauf:
  1. Das Lied wird analysiert: Tempo und Schläge (Beats) mit librosa.
  2. Jedes Foto bekommt eine ganze Zahl an Schlägen (meist 2, 4 oder 8),
     sodass jeder Bildwechsel genau auf einem Schlag liegt.
  3. Jedes Foto zoomt langsam (Ken-Burns-Effekt). Hochkant-Fotos im Querformat
     bekommen einen unscharfen Hintergrund statt schwarzer Balken.
  4. Das Lied läuft darunter und wird am Ende ausgeblendet.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

import librosa
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageDraw, ImageFont

FPS = 30
BILDTYPEN = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff")


def fotos_laden(ordner):
    dateien = sorted(
        os.path.join(ordner, f) for f in os.listdir(ordner) if f.lower().endswith(BILDTYPEN)
    )
    if not dateien:
        sys.exit(f"Keine Fotos in {ordner} gefunden.")
    # nach Aufnahmedatum sortieren, falls vorhanden
    def datum(p):
        try:
            exif = Image.open(p).getexif()
            return exif.get(36867) or exif.get(306) or os.path.basename(p)
        except Exception:
            return os.path.basename(p)
    return sorted(dateien, key=datum)


def schlaege_finden(lied):
    y, sr = librosa.load(lied, sr=22050, mono=True)
    dauer = len(y) / sr
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = [float(b) for b in beats]
    if len(beats) < 8:  # kaum Rhythmus erkennbar: gleichmäßiges Raster
        tempo = tempo or 100.0
        beats = list(np.arange(0.5, dauer, 60.0 / tempo))
    return beats, tempo, dauer


def schnitte_planen(beats, tempo, anzahl, liedlaenge, max_laenge):
    """Gibt die Schnittzeiten zurück: anzahl+1 Werte, alle auf Schlägen."""
    schlag = 60.0 / tempo
    nutzbar = min(liedlaenge - 1.0, max_laenge or liedlaenge)
    # Schläge pro Bild: Zweierpotenz, Bild soll 1,2 bis 4 Sekunden stehen
    pro_bild = (nutzbar - beats[0]) / anzahl / schlag
    kandidaten = [1, 2, 4, 8, 16]
    n = min(kandidaten, key=lambda k: abs(math.log(k / max(pro_bild, 0.5))))
    while n * schlag < 1.2 and n < 16:
        n *= 2
    while n * schlag > 4.5 and n > 1:
        n //= 2
    start = beats[0] if beats[0] < 1.5 else 0.0
    idx = [i * n for i in range(anzahl + 1)]
    zeiten = []
    for i in idx:
        if i < len(beats):
            zeiten.append(beats[i])
        else:  # Lied zu kurz für alle Fotos: Raster weiterführen
            zeiten.append(beats[-1] + (i - len(beats) + 1) * schlag)
    zeiten[0] = 0.0 if start == 0.0 else zeiten[0]
    # Bilder, die nicht mehr ins Lied passen, fallen weg
    while len(zeiten) > 2 and zeiten[-1] > liedlaenge - 0.3:
        zeiten.pop()
    return zeiten, n


def bild_vorbereiten(pfad, ziel, w, h):
    img = ImageOps.exif_transpose(Image.open(pfad)).convert("RGB")
    W, H = int(w * 1.15), int(h * 1.15)  # Reserve für den Zoom
    bild_q, ziel_q = img.width / img.height, W / H
    if abs(bild_q - ziel_q) / ziel_q < 0.25:  # ähnliches Format: füllend zuschneiden
        out = ImageOps.fit(img, (W, H), Image.LANCZOS)
    else:  # z. B. Hochkant im Querformat: unscharfer Hintergrund
        out = ImageOps.fit(img, (W // 4, H // 4), Image.LANCZOS).filter(ImageFilter.GaussianBlur(12))
        out = out.resize((W, H), Image.LANCZOS)
        out = Image.blend(out, Image.new("RGB", (W, H), (0, 0, 0)), 0.35)
        vorne = ImageOps.contain(img, (W, H), Image.LANCZOS)
        out.paste(vorne, ((W - vorne.width) // 2, (H - vorne.height) // 2))
    out.save(ziel, quality=92)


def titelbild(text, ziel, w, h):
    img = Image.new("RGB", (w, h), (8, 10, 14))
    d = ImageDraw.Draw(img)
    groesse = int(h * 0.09)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", groesse)
    except OSError:
        font = ImageFont.load_default()
    box = d.textbbox((0, 0), text, font=font)
    d.text(((w - box[2]) / 2, (h - box[3]) / 2), text, fill=(255, 255, 255), font=font)
    img.save(ziel, quality=95)


def clip_rendern(bild, ziel, frames, w, h, nr, stark):
    """Ein Foto als Clip mit sanftem Zoom; Richtung wechselt von Bild zu Bild."""
    rein = nr % 2 == 0
    z0, z1 = (1.0, 1.12) if rein else (1.12, 1.0)
    zoom = f"{z0}+({z1 - z0})*on/{max(frames - 1, 1)}"
    # leichter Schwenk je nach Bildnummer
    dx = ["iw/2-(iw/zoom/2)", "(iw-iw/zoom)*on/%d" % frames, "(iw-iw/zoom)*(1-on/%d)" % frames][nr % 3]
    vf = (
        f"zoompan=z='{zoom}':x='{dx}':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={FPS},"
        "format=yuv420p"
    )
    if stark:  # kurzer heller Blitz auf betonten Schlägen
        vf += ",fade=t=in:st=0:d=0.12:color=white"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", bild, "-vf", vf, "-frames:v", str(frames),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", str(FPS), ziel],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Fotos im Takt eines Liedes zu einem Video schneiden")
    ap.add_argument("fotos", help="Ordner mit den Fotos")
    ap.add_argument("lied", help="Musikdatei (mp3, m4a, wav …)")
    ap.add_argument("-o", "--ausgabe", default="urlaubsvideo.mp4")
    ap.add_argument("--hochkant", action="store_true", help="9:16 für Handy, Instagram, WhatsApp-Status")
    ap.add_argument("--titel", help="Titel am Anfang, z. B. 'Mallorca 2026'")
    ap.add_argument("--max", type=float, default=0, help="Höchstlänge in Sekunden (0 = ganzes Lied)")
    ap.add_argument("--blitz", action="store_true", help="weißer Blitz bei jedem 4. Bildwechsel")
    a = ap.parse_args()

    w, h = (1080, 1920) if a.hochkant else (1920, 1080)
    fotos = fotos_laden(a.fotos)
    print(f"{len(fotos)} Fotos gefunden. Analysiere das Lied …")
    beats, tempo, dauer = schlaege_finden(a.lied)
    print(f"Tempo: {tempo:.0f} Schläge pro Minute, Lied: {dauer:.0f} s, {len(beats)} Schläge erkannt.")

    tmp = tempfile.mkdtemp(prefix="urlaub_")
    try:
        bilder = []
        if a.titel:
            t = os.path.join(tmp, "titel.jpg")
            titelbild(a.titel, t, int(w * 1.15), int(h * 1.15))
            bilder.append(t)
        for i, f in enumerate(fotos):
            z = os.path.join(tmp, f"b{i:04d}.jpg")
            try:
                bild_vorbereiten(f, z, w, h)
                bilder.append(z)
            except Exception as e:
                print(f"  übersprungen (nicht lesbar): {os.path.basename(f)} – {e}")

        zeiten, n = schnitte_planen(beats, tempo, len(bilder), dauer, a.max)
        bilder = bilder[: len(zeiten) - 1]
        print(f"Bildwechsel alle {n} Schläge (≈ {n * 60 / tempo:.1f} s). {len(bilder)} Fotos im Video.")
        if len(bilder) < len(fotos) + (1 if a.titel else 0):
            print("  Hinweis: Das Lied ist zu kurz für alle Fotos, die letzten fallen weg.")

        # Frames ganzzahlig auf das Raster runden, damit nichts wegdriftet
        fr = [round(t * FPS) for t in zeiten]
        liste = os.path.join(tmp, "liste.txt")
        with open(liste, "w") as L:
            for i, b in enumerate(bilder):
                c = os.path.join(tmp, f"c{i:04d}.mp4")
                stark = a.blitz and i > 0 and i % 4 == 0
                clip_rendern(b, c, fr[i + 1] - fr[i], w, h, i, stark)
                L.write(f"file '{c}'\n")
                print(f"  Clip {i + 1}/{len(bilder)}", end="\r")
        print()

        start, ende = zeiten[0], zeiten[-1]
        laenge = ende - start
        ausblenden = min(3.0, laenge / 4)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", liste,
             "-ss", f"{start:.3f}", "-i", a.lied,
             "-filter_complex",
             f"[0:v]fade=t=in:st=0:d=0.6,fade=t=out:st={laenge - 1.2:.3f}:d=1.2[v];"
             f"[1:a]atrim=0:{laenge:.3f},afade=t=out:st={laenge - ausblenden:.3f}:d={ausblenden:.3f}[a]",
             "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
             a.ausgabe],
            check=True,
        )
        print(f"Fertig: {a.ausgabe} ({laenge:.0f} s)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
