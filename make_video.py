#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic — video maker.

Renders a fully programmatic vertical MP4 (540x960, 24 fps, 48 s) for the
80s New Age space magic fantasy pilot: violet nebula skies, chrome
geometry, glowing sigils, synth-pad audio, and a hooded traveller who
appears in the first shot and returns in the last. No borrowed clips,
art, music or characters: every pixel and every sample is generated here
(Python + PIL/numpy), then muxed with ffmpeg.

Run:  python3 make_video.py [output.mp4]
Default output is video.mp4 next to this file. Deterministic: fixed
seeds everywhere, single-threaded x264 encode, so two runs are
byte-identical.
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960
FPS = 24
DUR = 48.0
NFRAMES = int(DUR * FPS)  # 1152
SR = 44100

# Palette: deep violet / indigo nebula, chrome silver, cyan + magenta glow.
VIOLET = (58, 24, 110)
INDIGO = (26, 12, 52)
MAGENTA = (255, 46, 166)
CYAN = (46, 230, 255)
GOLD = (255, 210, 122)
SILVER_HI = (248, 250, 252)
SILVER_MID = (154, 167, 189)
SILVER_LO = (107, 122, 148)
CLOAK = (10, 6, 22)

_rng = np.random.default_rng(7)


def _gauss_blob(cx, cy, sx, sy, amp, color, HH, WW):
    """One soft radial colour blob on a (HH, WW, 3) float canvas."""
    y, x = np.mgrid[0:HH, 0:WW].astype(np.float32)
    g = np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    out = np.zeros((HH, WW, 3), np.float32)
    for c in range(3):
        out[:, :, c] = g * amp * color[c]
    return out


# Nebula canvas is larger than the frame: the sky drifts by cropping a
# moving window out of it (np.roll would wrap the gradient and draw a
# visible seam). Drift stays inside the margin for the whole 48 s.
WN, HN = W + 120, H + 80


def build_nebula():
    """Precompute the static nebula sky: vertical indigo gradient plus
    violet / magenta / teal blobs and fine dust, blurred soft."""
    top = np.array(INDIGO, np.float32)
    bot = np.array((6, 3, 18), np.float32)
    grad = np.zeros((HN, WN, 3), np.float32)
    for y in range(HN):
        f = y / (HN - 1)
        grad[y, :, :] = top * (1 - f) + bot * f
    sky = grad
    sky += _gauss_blob(150, 240, 260, 300, 0.55, (96, 38, 170), HN, WN)
    sky += _gauss_blob(430, 620, 300, 340, 0.50, (150, 30, 130), HN, WN)
    sky += _gauss_blob(280, 820, 240, 260, 0.42, (16, 90, 130), HN, WN)
    sky += _gauss_blob(90, 700, 180, 200, 0.35, (200, 40, 120), HN, WN)
    sky += _rng.normal(0, 6, (HN, WN, 3)).astype(np.float32)
    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), "RGB")
    img = img.filter(ImageFilter.GaussianBlur(28))
    return np.asarray(img)


NEBULA = build_nebula()

# Starfield: three parallax layers (x, y, radius, base alpha, colour, twinkle).
_STARS = []
for _layer, (n, rmax, drift) in enumerate([(150, 1.1, 1.5), (110, 1.6, 3.0), (60, 2.2, 5.0)]):
    xs = _rng.uniform(0, W, n)
    ys = _rng.uniform(0, H, n)
    rs = _rng.uniform(0.5, rmax, n)
    al = _rng.uniform(120, 255, n)
    ph = _rng.uniform(0, 2 * math.pi, n)
    fq = _rng.uniform(0.3, 1.4, n)
    col = _rng.choice(
        [(255, 255, 255), (191, 239, 255), (255, 233, 168), (255, 180, 220)], n
    )
    _STARS.append((xs, ys, rs, al, ph, fq, col, drift))


def _chrome_gradient():
    """Vertical metallic gradient strip, reused as fill for chrome shapes."""
    g = Image.new("L", (8, 256))
    stops = [(0, 248), (64, 154), (110, 232), (160, 107), (200, 223), (255, 190)]
    px = g.load()
    for y in range(256):
        for i in range(len(stops) - 1):
            y0, v0 = stops[i]
            y1, v1 = stops[i + 1]
            if y0 <= y <= y1:
                v = v0 + (v1 - v0) * (y - y0) / max(1, y1 - y0)
                break
        else:
            v = 190
        for x in range(8):
            px[x, y] = int(v)
    return g.resize((W, H))


CHROME_GRAD = _chrome_gradient()

# Vignette mask (multiply at the end) and grain seed base.
_vig_y, _vig_x = np.mgrid[0:H, 0:W].astype(np.float32)
_vig_d = np.sqrt(((_vig_x - W / 2) / (W * 0.62)) ** 2 + ((_vig_y - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - 0.38 * np.clip(_vig_d - 0.55, 0, 1) ** 2, 0.55, 1.0)


def chrome_fill(layer, polygon):
    """Fill a polygon on RGBA layer with the chrome gradient + silver tint."""
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    silver = Image.merge("RGBA", (
        CHROME_GRAD, CHROME_GRAD, CHROME_GRAD, Image.new("L", (W, H), 255)))
    grad.paste(silver, (0, 0), mask)
    layer.alpha_composite(grad)
    d = ImageDraw.Draw(layer)
    d.line(polygon + [polygon[0]], fill=(255, 255, 255, 200), width=2)
    return layer


def build_sigil(size=480):
    """Glowing runic circle: rings, radial ticks, 8-point star, orbit dots."""
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    c = size // 2
    d.ellipse([c - 225, c - 225, c + 225, c + 225], outline=MAGENTA + (220,), width=6)
    d.ellipse([c - 195, c - 195, c + 195, c + 195], outline=CYAN + (180,), width=3)
    d.ellipse([c - 120, c - 120, c + 120, c + 120], outline=GOLD + (160,), width=2)
    for k in range(12):
        a = 2 * math.pi * k / 12
        x0, y0 = c + 205 * math.cos(a), c + 205 * math.sin(a)
        x1, y1 = c + 225 * math.cos(a), c + 225 * math.sin(a)
        d.line([x0, y0, x1, y1], fill=CYAN + (200,), width=4)
        gx, gy = c + 160 * math.cos(a + 0.13), c + 160 * math.sin(a + 0.13)
        d.ellipse([gx - 7, gy - 7, gx + 7, gy + 7], outline=MAGENTA + (200,), width=3)
    for k in range(8):
        a = 2 * math.pi * k / 8 + math.pi / 8
        x0, y0 = c + 30 * math.cos(a), c + 30 * math.sin(a)
        x1, y1 = c + 150 * math.cos(a), c + 150 * math.sin(a)
        d.line([x0, y0, x1, y1], fill=(255, 255, 255, 150), width=2)
    d.ellipse([c - 26, c - 26, c + 26, c + 26], outline=(255, 255, 255, 220), width=3)
    return s


SIGIL = build_sigil()


def build_traveller(scale=1.0):
    """Hooded traveller silhouette (RGBA): hood, cloak, staff with orb.
    Facing away; two faint cyan eye glints under the hood."""
    tw, th = int(240 * scale), int(480 * scale)
    s = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    cx = tw // 2
    # Cloak: wide shoulders tapering to a wavy hem.
    cloak = [(cx - 78, 150), (cx - 62, 120), (cx - 30, 108), (cx + 30, 108),
             (cx + 62, 120), (cx + 78, 150), (cx + 66, 300), (cx + 84, 452),
             (cx + 40, 462), (cx + 8, 448), (cx - 12, 466), (cx - 48, 450),
             (cx - 84, 458), (cx - 70, 300)]
    d.polygon([(x * scale, y * scale) for x, y in cloak], fill=CLOAK + (255,))
    # Hood: pointed arc over the head, face in shadow.
    d.ellipse([cx - 46, 18, cx + 46, 108], fill=CLOAK + (255,))
    d.polygon([(cx - 46, 70), (cx, 2), (cx + 46, 70), (cx + 30, 96),
               (cx - 30, 96)], fill=CLOAK + (255,))
    d.ellipse([cx - 26, 46, cx + 26, 96], fill=(4, 2, 10, 255))
    d.ellipse([cx - 16, 62, cx - 8, 70], fill=CYAN + (230,))
    d.ellipse([cx + 8, 62, cx + 16, 70], fill=CYAN + (230,))
    # Staff with a glowing orb, held to the right.
    d.line([cx + 88, 60, cx + 88, 460], fill=(30, 22, 48, 255), width=7)
    d.ellipse([cx + 70, 30, cx + 106, 66], outline=GOLD + (255,), width=3)
    d.ellipse([cx + 76, 36, cx + 100, 60], fill=GOLD + (255,))
    # Cyan rim light along the cloak's left edge.
    d.line([(cx - 78, 150), (cx - 70, 300), (cx - 84, 458)],
           fill=CYAN + (170,), width=3)
    return s


TRAVELLER = build_traveller(1.0)


# ---------------------------------------------------------------- SCENES
def _sky(t):
    """Nebula background, slowly drifting, with twinkling parallax stars."""
    dy = int(t * 1.6) % (HN - H)
    dx = int(t * 2.4) % (WN - W)
    bg = NEBULA[dy:dy + H, dx:dx + W]
    img = Image.fromarray(bg, "RGB").convert("RGBA")
    stars = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(stars)
    for xs, ys, rs, al, ph, fq, col, drift in _STARS:
        off = (t * drift) % H
        for x, y, r, a, p, f, c in zip(xs, ys, rs, al, ph, fq, col):
            yy = (y + off) % H
            tw = 0.55 + 0.45 * math.sin(2 * math.pi * f * t + p)
            alpha = int(a * tw)
            if alpha < 25:
                continue
            d.ellipse([x - r, yy - r, x + r, yy + r],
                      fill=tuple(c) + (alpha,))
    img.alpha_composite(stars)
    return img


def _glow(img, strength=0.35):
    """Soft bloom: blurred downscaled copy screen-blended back on."""
    small = img.convert("RGB").resize((W // 4, H // 4))
    small = small.filter(ImageFilter.GaussianBlur(6)).resize((W, H))
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    gl = np.asarray(small).astype(np.float32)
    scr = 255.0 - (255.0 - base) * (255.0 - gl) / 255.0
    out = base * (1 - strength) + scr * strength
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def _finish(img, frame_idx):
    """Vignette + VHS grain, deterministic per frame index."""
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr *= VIGNETTE[:, :, None]
    grng = np.random.default_rng(1000 + frame_idx)
    arr += grng.normal(0, 5.0, (H, W, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _paste(img, layer, cx, cy, angle=0, scale=1.0):
    """Paste an RGBA layer centred at (cx, cy), rotated and scaled."""
    w, h = layer.size
    l = layer.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    if angle:
        l = l.rotate(angle, resample=Image.BICUBIC, center=(l.width // 2, l.height // 2))
    img.alpha_composite(l, (int(cx - l.width // 2), int(cy - l.height // 2)))
    return img


def _pyramid(img, cx, cy, size, t):
    """Chrome pyramid: two gradient faces + bright apex edges."""
    apex = (cx, cy - size)
    bl = (cx - size * 0.95, cy + size * 0.62)
    br = (cx + size * 0.95, cy + size * 0.62)
    mid = (cx, cy + size * 0.62)
    chrome_fill(img, [apex, bl, mid])
    chrome_fill(img, [apex, mid, br])
    d = ImageDraw.Draw(img)
    d.line([apex, bl, br, apex], fill=(255, 255, 255, 220), width=3)
    d.line([apex, mid], fill=(255, 255, 255, 160), width=2)
    return img


def _ring(img, cx, cy, r, t):
    """Chrome orbit ring with a rotating bright arc."""
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r * 0.42, cx + r, cy + r * 0.42],
              outline=SILVER_MID + (200,), width=7)
    a0 = (t * 40) % 360
    d.arc([cx - r, cy - r * 0.42, cx + r, cy + r * 0.42],
          start=a0, end=a0 + 70, fill=(255, 255, 255, 240), width=9)
    return img


def scene1(img, t):
    """0-8s cold open: traveller large, back to viewer; sigil ignites
    behind him in the first two seconds."""
    lt = t  # 0..8
    grow = min(1.0, lt / 2.0)
    ease = 1 - (1 - grow) ** 3
    sig = SIGIL.resize((int(560 * (0.4 + 0.6 * ease)),) * 2, Image.BICUBIC)
    sig = sig.rotate(lt * 6, resample=Image.BICUBIC, center=(sig.width // 2, sig.height // 2))
    img.alpha_composite(sig, (W // 2 - sig.width // 2, 300 - sig.height // 2))
    tr = TRAVELLER.resize((int(240 * (0.92 + 0.08 * ease)), int(480 * (0.92 + 0.08 * ease))),
                          Image.BICUBIC)
    img.alpha_composite(tr, (W // 2 - tr.width // 2, 470))
    d = ImageDraw.Draw(img)
    d.ellipse([W // 2 - 90, 380, W // 2 + 90, 560], outline=CYAN + (int(120 * ease),), width=2)
    return img


def scene2(img, t):
    """8-20s: chrome pyramid + orbit ring; traveller small, walking."""
    lt = t - 8.0
    _pyramid(img, W // 2, 430, 150 + 18 * math.sin(lt * 0.25), t)
    _ring(img, W // 2, 430, 215, t)
    _paste(img, SIGIL, W // 2, 210, angle=lt * 10, scale=0.28)
    x = 60 + (W - 120) * (lt / 12.0)
    _paste(img, TRAVELLER, x, 800, scale=0.42)
    return img


def scene3(img, t):
    """20-32s: the sigil fills the frame; glyphs orbit; traveller inside."""
    lt = t - 20.0
    pulse = 1.0 + 0.06 * math.sin(lt * 1.4)
    _paste(img, SIGIL, W // 2, H // 2 - 40, angle=lt * 12, scale=1.35 * pulse)
    _paste(img, SIGIL, W // 2, H // 2 - 40, angle=-lt * 22, scale=0.7)
    _paste(img, TRAVELLER, W // 2, H // 2 + 130, scale=0.55)
    return img


def scene4(img, t):
    """32-41s: chrome monoliths on a glowing horizon; traveller crosses."""
    lt = t - 32.0
    d = ImageDraw.Draw(img)
    horizon = 640
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rectangle([0, horizon - 60, W, horizon + 90], fill=MAGENTA + (70,))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(30)))
    for i, (mx, mw, mh) in enumerate([(70, 62, 300), (200, 84, 430), (350, 70, 360), (460, 56, 260)]):
        sway = 6 * math.sin(lt * 0.5 + i)
        top = horizon - mh + sway
        chrome_fill(img, [(mx, horizon), (mx + mw, horizon), (mx + mw, top), (mx, top)])
        d.line([(mx, top), (mx + mw, top)], fill=(255, 255, 255, 220), width=2)
    x = 40 + (W - 80) * (lt / 9.0)
    _paste(img, TRAVELLER, x, horizon - 60, scale=0.5)
    return img


def scene5(img, t):
    """41-48s: the traveller returns — centre frame, facing out, sigil
    blooming behind him as the pilot closes."""
    lt = t - 41.0
    bloom = min(1.0, lt / 2.5)
    ease = 1 - (1 - bloom) ** 3
    _paste(img, SIGIL, W // 2, 400, angle=lt * 5, scale=0.9 + 0.55 * ease)
    tr = TRAVELLER.resize((int(240 * (0.85 + 0.15 * ease)), int(480 * (0.85 + 0.15 * ease))),
                          Image.BICUBIC)
    img.alpha_composite(tr, (W // 2 - tr.width // 2, 460))
    d = ImageDraw.Draw(img)
    d.ellipse([W // 2 - 130, 340, W // 2 + 130, 600],
              outline=GOLD + (int(150 * ease),), width=3)
    return img


_SCENES = [(0.0, 8.0, scene1), (8.0, 20.0, scene2), (20.0, 32.0, scene3),
           (32.0, 41.0, scene4), (41.0, 48.0, scene5)]
XFADE = 0.8


def _scene_frame(t):
    for start, end, fn in _SCENES:
        if start <= t < end or (t >= 48.0 and fn is scene5):
            img = _sky(t)
            return fn(img, t)
    img = _sky(t)
    return scene5(img, t)


def frame_at(t, frame_idx):
    """Full frame at time t, with 0.8 s crossfades at scene boundaries."""
    img = _scene_frame(t)
    for start, end, _fn in _SCENES[1:]:
        if abs(t - start) < XFADE / 2:
            prev = _scene_frame(start - XFADE / 2 - 0.001)
            nxt = _scene_frame(start + XFADE / 2)
            f = (t - (start - XFADE / 2)) / XFADE
            img = Image.blend(prev.convert("RGB"), nxt.convert("RGB"), f).convert("RGBA")
            break
    img = _glow(img)
    return _finish(img, frame_idx)


# ----------------------------------------------------------------- AUDIO
# Synth pads: slow-attack chord pads + soft pentatonic arpeggio + sub
# drone, all sine-based, written as 16-bit PCM WAV with the stdlib.
CHORDS = [  # (root, [semitone offsets from root]) — Am9, Fmaj7, Cmaj7, G6
    (110.00, [0, 3, 7, 10, 14]),    # A2: A C E G B
    (87.31, [0, 4, 7, 11, 14]),     # F2: F A C E G
    (130.81, [0, 4, 7, 11, 14]),    # C3: C E G B D
    (98.00, [0, 4, 7, 9, 14]),      # G2: G B D E A
]
CHORD_LEN = 12.0
ARP_NOTES = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33]


def _note_freq(root, semis):
    return root * (2.0 ** (semis / 12.0))


def synth_audio(path, duration=DUR):
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float64) / SR
    mix = np.zeros(n, np.float64)
    # Pads: each chord fades in over 4 s, holds, fades out over 4 s.
    for ci, (root, semis) in enumerate(CHORDS):
        start = ci * CHORD_LEN
        end = min(duration, start + CHORD_LEN)
        seg = slice(int(start * SR), int(end * SR))
        tt = t[seg] - start
        env = np.ones_like(tt)
        env = np.minimum(env, tt / 4.0)
        env = np.minimum(env, (end - start - tt) / 4.0)
        env = np.clip(env, 0, 1)
        env = env * env * (3 - 2 * env)  # smoothstep
        pad = np.zeros_like(tt)
        for s in semis:
            f = _note_freq(root, s)
            pad += np.sin(2 * np.pi * f * tt)
            pad += 0.35 * np.sin(2 * np.pi * f * 1.003 * tt)  # detune chorus
            pad += 0.18 * np.sin(2 * np.pi * f * 2.0 * tt)    # octave shimmer
        pad *= 0.16 / len(semis)
        pad *= 1.0 + 0.12 * np.sin(2 * np.pi * 0.08 * tt)     # slow tremolo
        mix[seg] += pad * env
    # Arpeggio: soft plucks every 0.75 s, pentatonic, decaying.
    step = 0.75
    arp_rng = np.random.default_rng(42)
    k = 0
    while k * step < duration:
        at = k * step
        f = ARP_NOTES[int(arp_rng.integers(0, len(ARP_NOTES)))]
        seg = slice(int(at * SR), min(n, int((at + 2.2) * SR)))
        tt = t[seg] - at
        pluck = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2.4)
        pluck += 0.4 * np.sin(2 * np.pi * f * 2 * tt) * np.exp(-tt * 3.2)
        mix[seg] += pluck * 0.10
        k += 1
    # Sub drone: 55 Hz, steady, very low.
    mix += 0.05 * np.sin(2 * np.pi * 55.0 * t)
    # Master fade in/out and normalize to -3 dBFS.
    fade = np.ones(n)
    fade[: 2 * SR] = np.linspace(0, 1, 2 * SR)
    fade[-2 * SR:] = np.linspace(1, 0, 2 * SR)
    mix *= fade
    peak = np.max(np.abs(mix)) or 1.0
    mix *= (0.7079 / peak)
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())
    return path


# ----------------------------------------------------------------- RENDER
def render_video(out_path, frames_dir="/tmp/astral-frames",
                 audio_path="/tmp/astral-audio.wav"):
    """Render all frames, synth the audio, mux with ffmpeg (single
    thread, for a deterministic encode), chmod 0644, print the path."""
    import shutil
    import time

    os.makedirs(frames_dir, exist_ok=True)
    t0 = time.time()
    for i in range(NFRAMES):
        t = i / FPS
        frame = frame_at(t, i)
        frame.save(os.path.join(frames_dir, "f%04d.png" % i))
        if (i + 1) % 240 == 0 or i == 0:
            print("frame %d/%d (%.1fs)" % (i + 1, NFRAMES, time.time() - t0),
                  flush=True)
    print("frames done in %.1fs" % (time.time() - t0), flush=True)
    synth_audio(audio_path)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-framerate", str(FPS), "-i", os.path.join(frames_dir, "f%04d.png"),
           "-i", audio_path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-threads", "1",
           "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", "-shortest", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("ffmpeg mux failed (exit %d)" % r.returncode)
    os.chmod(out_path, 0o644)
    print("rendered %s in %.1fs" % (out_path, time.time() - t0), flush=True)
    return out_path


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    out = argv[1] if len(argv) > 1 else os.path.join(here, "video.mp4")
    render_video(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
