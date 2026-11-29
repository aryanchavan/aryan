#!/usr/bin/env python3
"""
Parametric 3D-printable vinyl record generator.

Outputs two watertight binary STL files (same coordinate system, so they
import as one assembled object in a slicer for multi-colour printing):

  vinyl_body.stl   grooved disc with a recessed label area + spindle hole
  vinyl_label.stl  centre label whose surface is a relief of an image

The label art is a height map: brighter pixels are raised higher.  By default
a text label for "Songs in the Key of Life" is generated.  To put the real
album cover on the label, supply your own copy of the artwork:

    python3 make_vinyl.py --cover path/to/cover.jpg

Dependencies: numpy, Pillow.
"""
import argparse
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

# ----------------------------------------------------------------------------
# STL helpers
# ----------------------------------------------------------------------------

def write_stl(path, verts, faces, name="vinyl"):
    tri = verts[faces]                                   # (F,3,3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln == 0, 1, ln), 0)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b"\0"))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(rec.tobytes())


def check_mesh(verts, faces):
    """Return (watertight, signed_volume). Watertight == every directed edge
    appears exactly once and has exactly one opposite partner."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = e[:, 0].astype(np.int64) * len(verts) + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * len(verts) + e[:, 0]
    k, c = np.unique(key, return_counts=True)
    ok = (c == 1).all() and np.isin(rkey, k).all()
    t = verts[faces].astype(np.float64)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    return bool(ok), vol


# ----------------------------------------------------------------------------
# Record body: revolve a closed (r, z) profile
# ----------------------------------------------------------------------------

def revolve(profile, nseg):
    n = len(profile)
    th = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    r = profile[:, 0][:, None]
    z = np.repeat(profile[:, 1][:, None], nseg, axis=1)
    verts = np.stack([r * np.cos(th), r * np.sin(th), z], axis=-1).reshape(-1, 3)
    faces = []
    i = np.arange(n)[:, None]
    j = np.arange(nseg)[None, :]
    a = (i * nseg + j)
    b = (i * nseg + (j + 1) % nseg)
    c = (((i + 1) % n) * nseg + (j + 1) % nseg)
    d = (((i + 1) % n) * nseg + j)
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([a, c, d], -1).reshape(-1, 3)])
    ok, vol = check_mesh(verts, faces)
    if vol < 0:
        faces = faces[:, ::-1].copy()
    return verts, faces


def body_profile(a):
    R, T = a.diameter / 2, a.thickness
    hole_r = a.hole / 2
    label_r = a.label_diameter / 2
    p = a.groove_pitch
    g_out = R - a.lead_in
    g_in = label_r + a.lead_out
    n_groove = int((g_out - g_in) / p)
    # evenly spaced flat "gaps" between tracks
    gaps = set()
    for k in range(1, a.tracks):
        gaps.add(int(round(n_groove * k / a.tracks)))

    pts = [(hole_r, 0.0), (R, 0.0),                    # bottom, left -> right
           (R, T + a.lip), (R - a.lip_width, T + a.lip),
           (R - a.lip_width, T)]                       # outer rim lip
    for k in range(n_groove):
        r0 = g_out - k * p
        pts.append((r0, T))
        pts.append((r0 - p / 2, T if k in gaps else T - a.groove_depth))
    pts.append((g_out - n_groove * p, T))
    pts += [(label_r, T), (label_r, T - a.recess), (hole_r, T - a.recess)]
    # drop any non-monotonic duplicates caused by the lip / lead-in overlap
    out = [pts[0]]
    for q in pts[1:]:
        if abs(q[0] - out[-1][0]) > 1e-6 or abs(q[1] - out[-1][1]) > 1e-6:
            out.append(q)
    return np.array(out, dtype=np.float64)


# ----------------------------------------------------------------------------
# Label art (height map, 0..1)
# ----------------------------------------------------------------------------

def _font(size, bold=True):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation"):
        try:
            return ImageFont.truetype(os.path.join(d, name), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def text_label(S, title, artist):
    """Placeholder label: sun motif + text, white = raised."""
    im = Image.new("L", (S, S), 40)
    d = ImageDraw.Draw(im)
    c = S / 2
    # concentric rings
    for k, rr in enumerate((0.97, 0.93)):
        w = max(3, S // 120)
        d.ellipse([c - rr * c, c - rr * c, c + rr * c, c + rr * c], outline=200, width=w)
    # sun with rays (the "life" motif)
    sy = S * 0.83
    sr = S * 0.045
    d.ellipse([c - sr, sy - sr, c + sr, sy + sr], fill=255)
    for k in range(16):
        ang = 2 * np.pi * k / 16
        r1, r2 = sr * 1.35, sr * (2.0 if k % 2 == 0 else 1.7)
        d.line([c + r1 * np.cos(ang), sy + r1 * np.sin(ang),
                c + r2 * np.cos(ang), sy + r2 * np.sin(ang)], fill=255, width=max(3, S // 140))

    def centered(txt, y, size):
        f = _font(size)
        w = d.textlength(txt, font=f)
        d.text((c - w / 2, y), txt, font=f, fill=255)

    centered(artist.upper(), S * 0.18, int(S * 0.066))
    centered("33 1/3 RPM", S * 0.31, int(S * 0.04))
    lines = title.upper().split("|")
    y = S * 0.595
    for ln in lines:
        centered(ln, y, int(S * 0.06))
        y += S * 0.07
    # spindle-hole keep-out marker is handled by the mesh itself
    return im.filter(ImageFilter.GaussianBlur(S / 900))


def cover_label(path, S, invert, contrast):
    im = Image.open(path).convert("L")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    im = im.resize((S, S), Image.LANCZOS)
    if contrast:
        im = ImageOps.autocontrast(im, cutoff=1)
    if invert:
        im = ImageOps.invert(im)
    return im.filter(ImageFilter.GaussianBlur(S / 1500))


# ----------------------------------------------------------------------------
# Label mesh: polar height-field annulus
# ----------------------------------------------------------------------------

def label_mesh(img, a):
    S = img.size[0]
    arr = np.asarray(img, dtype=np.float64) / 255.0
    r_in, r_out = a.hole / 2, a.label_diameter / 2 - a.clearance
    z0 = a.thickness - a.recess
    nr, nt = a.label_rings, a.label_segments
    rs = np.linspace(r_in, r_out, nr + 1)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    R, TH = np.meshgrid(rs, th, indexing="ij")           # (nr+1, nt)
    # sample image (bilinear); image circle radius == label outer radius
    u = S / 2 + (R / (a.label_diameter / 2)) * (S / 2 - 1) * np.cos(TH)
    v = S / 2 - (R / (a.label_diameter / 2)) * (S / 2 - 1) * np.sin(TH)
    u = np.clip(u, 0, S - 1.001)
    v = np.clip(v, 0, S - 1.001)
    u0, v0 = u.astype(int), v.astype(int)
    fu, fv = u - u0, v - v0
    val = (arr[v0, u0] * (1 - fu) * (1 - fv) + arr[v0, u0 + 1] * fu * (1 - fv) +
           arr[v0 + 1, u0] * (1 - fu) * fv + arr[v0 + 1, u0 + 1] * fu * fv)
    if a.label_invert_relief:
        val = 1 - val
    z_top = a.thickness + a.label_relief * val           # flush at 0, raised at 1
    top = np.stack([R * np.cos(TH), R * np.sin(TH), z_top], -1).reshape(-1, 3)
    nb = len(top)
    th1 = th
    bot = np.concatenate([
        np.stack([r_in * np.cos(th1), r_in * np.sin(th1), np.full(nt, z0)], -1),
        np.stack([r_out * np.cos(th1), r_out * np.sin(th1), np.full(nt, z0)], -1)])
    verts = np.concatenate([top, bot])
    bi = nb            # inner bottom ring start
    bo = nb + nt       # outer bottom ring start
    j = np.arange(nt)
    j1 = (j + 1) % nt
    F = []
    # top surface (normal +z)
    i = np.arange(nr)[:, None]
    jj, jj1 = j[None, :], j1[None, :]
    a_ = i * nt + jj
    b_ = (i + 1) * nt + jj
    c_ = (i + 1) * nt + jj1
    d_ = i * nt + jj1
    F += [np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)]
    # outer wall (normal +r)
    t_j, t_j1 = nr * nt + j, nr * nt + j1
    b_j, b_j1 = bo + j, bo + j1
    F += [np.stack([b_j, b_j1, t_j1], -1), np.stack([b_j, t_j1, t_j], -1)]
    # inner wall (normal -r)
    t_j, t_j1 = j, j1
    b_j, b_j1 = bi + j, bi + j1
    F += [np.stack([b_j, t_j1, b_j1], -1), np.stack([b_j, t_j, t_j1], -1)]
    # bottom (normal -z)
    A, B, C, D = bi + j, bo + j, bo + j1, bi + j1
    F += [np.stack([A, C, B], -1), np.stack([A, D, C], -1)]
    faces = np.concatenate(F)
    return verts, faces


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    ap.add_argument("--cover", help="album-cover image to emboss on the label (your own copy)")
    ap.add_argument("--invert", action="store_true", help="invert cover brightness")
    ap.add_argument("--no-contrast", action="store_true")
    ap.add_argument("--title", default="Songs in the|Key of Life")
    ap.add_argument("--artist", default="Stevie Wonder")
    ap.add_argument("--diameter", type=float, default=150.0, help="record diameter, mm (12in LP = 300)")
    ap.add_argument("--thickness", type=float, default=2.4)
    ap.add_argument("--hole", type=float, default=7.24, help="spindle hole diameter (standard 7.24)")
    ap.add_argument("--label-diameter", type=float, default=50.0)
    ap.add_argument("--recess", type=float, default=1.0, help="label recess depth")
    ap.add_argument("--label-relief", type=float, default=0.8, help="max relief height above surface")
    ap.add_argument("--label-invert-relief", action="store_true")
    ap.add_argument("--clearance", type=float, default=0.0, help="radial gap between label and recess")
    ap.add_argument("--groove-pitch", type=float, default=0.8)
    ap.add_argument("--groove-depth", type=float, default=0.2)
    ap.add_argument("--tracks", type=int, default=6, help="number of track sections (gaps = tracks-1)")
    ap.add_argument("--lead-in", type=float, default=5.0)
    ap.add_argument("--lead-out", type=float, default=7.0)
    ap.add_argument("--lip", type=float, default=0.2)
    ap.add_argument("--lip-width", type=float, default=1.5)
    ap.add_argument("--segments", type=int, default=720)
    ap.add_argument("--label-segments", type=int, default=720)
    ap.add_argument("--label-rings", type=int, default=160)
    ap.add_argument("--img-size", type=int, default=1400)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)

    # body
    bv, bf = revolve(body_profile(a), a.segments)
    ok, vol = check_mesh(bv, bf)
    write_stl(os.path.join(a.out, "vinyl_body.stl"), bv, bf, "vinyl_body")
    print(f"body : {len(bf):>8} tris  watertight={ok}  volume={vol/1000:.1f} cm3")

    # label
    if a.cover:
        img = cover_label(a.cover, a.img_size, a.invert, not a.no_contrast)
    else:
        img = text_label(a.img_size, a.title, a.artist)
    img.save(os.path.join(a.out, "label_heightmap.png"))
    lv, lf = label_mesh(img, a)
    ok2, vol2 = check_mesh(lv, lf)
    write_stl(os.path.join(a.out, "vinyl_label.stl"), lv, lf, "vinyl_label")
    print(f"label: {len(lf):>8} tris  watertight={ok2}  volume={vol2/1000:.1f} cm3")
    bb = np.concatenate([bv, lv])
    print("bbox mm:", np.round(bb.min(0), 2), "->", np.round(bb.max(0), 2))


if __name__ == "__main__":
    main()
