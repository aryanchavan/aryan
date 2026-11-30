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
# Multi-colour label: posterise the cover into N flat colours, one STL each
# ----------------------------------------------------------------------------

def posterize(path, S, k, pad, seed=1):
    """Return (label_map[S,S] int, palette[k,3] uint8, preview RGB image)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    # pad (replicating edge pixels) so the circular label can reach the corners'
    # artwork instead of clipping it
    px = int(m * pad)
    arr = np.pad(np.asarray(im), ((px, px), (px, px), (0, 0)), mode="edge")
    im = Image.fromarray(arr).resize((S, S), Image.LANCZOS)
    im = ImageOps.autocontrast(im, cutoff=1)
    im = im.filter(ImageFilter.UnsharpMask(radius=S / 250, percent=120, threshold=2))
    x = np.asarray(im, dtype=np.float64).reshape(-1, 3)
    # k-means++ seeding then Lloyd iterations on a subsample, biased to keep
    # small bright details (title lettering) by seeding the lightest/darkest
    rng = np.random.default_rng(seed)
    sub = x[rng.choice(len(x), 60000, replace=False)]
    lum = sub @ [0.299, 0.587, 0.114]
    cent = [sub[lum.argmin()], sub[np.argsort(lum)[int(len(lum) * 0.995)]]]
    while len(cent) < k:
        d = np.min([((sub - c) ** 2).sum(1) for c in cent], axis=0)
        cent.append(sub[rng.choice(len(sub), p=d / d.sum())])
    cent = np.array(cent)
    for _ in range(25):
        lab = ((sub[:, None, :] - cent[None]) ** 2).sum(2).argmin(1)
        for c in range(k):
            if (lab == c).any():
                cent[c] = sub[lab == c].mean(0)
    d = np.stack([((x - c) ** 2).sum(1) for c in cent], axis=1)
    labels = d.argmin(1).reshape(S, S)
    # majority (mode) filter to remove isolated speckle
    for _ in range(2):
        pad_l = np.pad(labels, 1, mode="edge")
        votes = np.zeros((k, S, S), np.int16)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                v = pad_l[dy:dy + S, dx:dx + S]
                for c in range(k):
                    votes[c] += (v == c)
        labels = votes.argmax(0)
    pal = np.clip(cent, 0, 255).astype(np.uint8)
    return labels, pal, Image.fromarray(pal[labels])


def colour_part_meshes(labels, k, a):
    """One watertight mesh per colour: union of polar cells, flat top at the
    record surface, bottom at the recess floor."""
    S = labels.shape[0]
    r_in, r_out = a.hole / 2, a.label_diameter / 2 - a.clearance
    z0, z1 = a.thickness - a.recess, a.thickness
    nr, nt = a.label_rings, a.label_segments
    rs = np.linspace(r_in, r_out, nr + 1)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    # label per cell, sampled at cell centres
    rc = (rs[:-1] + rs[1:]) / 2
    tc = th + np.pi / nt
    Rc, Tc = np.meshgrid(rc, tc, indexing="ij")
    u = np.clip((S / 2 + Rc / (a.label_diameter / 2) * (S / 2 - 1) * np.cos(Tc)).round().astype(int), 0, S - 1)
    v = np.clip((S / 2 - Rc / (a.label_diameter / 2) * (S / 2 - 1) * np.sin(Tc)).round().astype(int), 0, S - 1)
    cell = labels[v, u].copy()                           # (nr, nt)
    # Remove corner-only contacts (two same-colour cells touching diagonally
    # with the other two cells of the 2x2 block a different colour): they make
    # non-manifold vertices.  Grow the part by one cell until none remain.
    for _ in range(50):
        changed = 0
        A = cell[:-1, :]
        B = np.roll(cell, -1, axis=1)[:-1, :]            # (i, j+1)
        C = cell[1:, :]                                  # (i+1, j)
        D = np.roll(cell, -1, axis=1)[1:, :]             # (i+1, j+1)
        m1 = (A == D) & (B != A) & (C != A)              # A,D diagonal
        m2 = (B == C) & (A != B) & (D != B)              # B,C anti-diagonal
        ii, jj = np.nonzero(m1)
        if len(ii):
            cell[ii, (jj + 1) % nt] = cell[ii, jj]
            changed += len(ii)
        ii, jj = np.nonzero(m2 & ~m1)
        if len(ii):
            cell[ii, jj] = cell[ii, (jj + 1) % nt]
            changed += len(ii)
        if not changed:
            break

    R, TH = np.meshgrid(rs, th, indexing="ij")           # vertex grid (nr+1, nt)
    X, Y = R * np.cos(TH), R * np.sin(TH)
    top = np.stack([X, Y, np.full_like(X, z1)], -1).reshape(-1, 3)
    bot = np.stack([X, Y, np.full_like(X, z0)], -1).reshape(-1, 3)
    allv = np.concatenate([top, bot])
    nb = len(top)
    vid = lambda i, j: (i * nt + (j % nt))               # top vertex index
    parts = []
    for c in range(k):
        M = cell == c
        ii, jj = np.nonzero(M)
        F = []
        A_, B_, C_, D_ = vid(ii, jj), vid(ii + 1, jj), vid(ii + 1, jj + 1), vid(ii, jj + 1)
        F += [np.stack([A_, B_, C_], -1), np.stack([A_, C_, D_], -1)]                 # top +z
        F += [np.stack([A_ + nb, C_ + nb, B_ + nb], -1), np.stack([A_ + nb, D_ + nb, C_ + nb], -1)]  # bottom -z
        up = lambda t: t                                                           # top idx
        dn = lambda t: t + nb                                                      # bottom idx
        # inner wall (-r): neighbour inward missing
        miss = (ii == 0) | ~M[np.maximum(ii - 1, 0), jj]
        i0, j0 = ii[miss], jj[miss]
        p, q = vid(i0, j0), vid(i0, j0 + 1)
        F += [np.stack([dn(p), up(q), dn(q)], -1), np.stack([dn(p), up(p), up(q)], -1)]
        # outer wall (+r)
        miss = (ii == nr - 1) | ~M[np.minimum(ii + 1, nr - 1), jj]
        i0, j0 = ii[miss], jj[miss]
        p, q = vid(i0 + 1, j0), vid(i0 + 1, j0 + 1)
        F += [np.stack([dn(p), dn(q), up(q)], -1), np.stack([dn(p), up(q), up(p)], -1)]
        # wall at theta_j (normal -theta): neighbour j-1 missing
        miss = ~M[ii, (jj - 1) % nt]
        i0, j0 = ii[miss], jj[miss]
        p, q = vid(i0, j0), vid(i0 + 1, j0)
        F += [np.stack([dn(p), dn(q), up(q)], -1), np.stack([dn(p), up(q), up(p)], -1)]
        # wall at theta_{j+1} (normal +theta): neighbour j+1 missing
        miss = ~M[ii, (jj + 1) % nt]
        i0, j0 = ii[miss], jj[miss]
        p, q = vid(i0, j0 + 1), vid(i0 + 1, j0 + 1)
        F += [np.stack([dn(p), up(q), dn(q)], -1), np.stack([dn(p), up(p), up(q)], -1)]
        f = np.concatenate(F)
        used = np.unique(f)
        remap = np.full(len(allv), -1, np.int64)
        remap[used] = np.arange(len(used))
        parts.append((allv[used], remap[f]))
    return parts


def single_piece_mesh(labels, pal, a):
    """ONE watertight solid: grooved disc whose label zone is a stepped relief
    (one height level per colour).  Colour comes from filament changes at the
    level heights, so no separate parts are needed.  Returns verts, faces, info."""
    S = labels.shape[0]
    R, T = a.diameter / 2, a.thickness
    hole_r, label_r = a.hole / 2, a.label_diameter / 2
    k = len(pal)
    lum = pal.astype(float) @ [0.299, 0.587, 0.114]
    order = np.argsort(lum)                      # darkest first -> lowest level
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    nt = a.label_segments
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)

    # radial rows: fine uniform rows over the label zone, then the exact groove profile
    n_l = int((label_r - hole_r) / a.row_step)
    r_label = np.linspace(hole_r, label_r, n_l, endpoint=False)
    prof = body_profile(a)
    top = []
    for r, z in prof[2:]:
        top.append((r, z))
        if abs(r - label_r) < 1e-9:
            break
    top = np.array(top[::-1])                    # ascending radius, starts at (label_r, T)
    r_prof, z_prof = top[:, 0].copy(), top[:, 1].copy()
    for i in range(1, len(r_prof)):              # turn vertical steps into 0.01 mm slopes
        if r_prof[i] <= r_prof[i - 1] + 1e-6:
            r_prof[i] = r_prof[i - 1] + 0.01
    rows = np.concatenate([r_label, r_prof])
    nrow = len(rows)

    Z = np.empty((nrow, nt))
    Rm, TH = np.meshgrid(r_label, th, indexing="ij")
    u = np.clip((S / 2 + Rm / label_r * (S / 2 - 1) * np.cos(TH)).round().astype(int), 0, S - 1)
    v = np.clip((S / 2 - Rm / label_r * (S / 2 - 1) * np.sin(TH)).round().astype(int), 0, S - 1)
    level = rank[labels[v, u]].astype(float)
    level[Rm > label_r - a.border] = 0           # dark border ring around the label
    Z[:n_l] = T + level * a.level_step
    Z[n_l:] = z_prof[:, None]

    RR, TT = np.meshgrid(rows, th, indexing="ij")
    topv = np.stack([RR * np.cos(TT), RR * np.sin(TT), Z], -1).reshape(-1, 3)
    nb = len(topv)
    Rb = np.array([rows[0], rows[-1]])
    bot = np.concatenate([np.stack([Rb[0] * np.cos(th), Rb[0] * np.sin(th), np.zeros(nt)], -1),
                          np.stack([Rb[1] * np.cos(th), Rb[1] * np.sin(th), np.zeros(nt)], -1)])
    verts = np.concatenate([topv, bot])
    bi, bo = nb, nb + nt
    j = np.arange(nt)
    j1 = (j + 1) % nt
    F = []
    i = np.arange(nrow - 1)[:, None]
    jj, jj1 = j[None, :], j1[None, :]
    a_, b_, c_, d_ = i * nt + jj, (i + 1) * nt + jj, (i + 1) * nt + jj1, i * nt + jj1
    F += [np.stack([a_, b_, c_], -1).reshape(-1, 3), np.stack([a_, c_, d_], -1).reshape(-1, 3)]
    t_j, t_j1 = (nrow - 1) * nt + j, (nrow - 1) * nt + j1           # outer wall (+r)
    b_j, b_j1 = bo + j, bo + j1
    F += [np.stack([b_j, b_j1, t_j1], -1), np.stack([b_j, t_j1, t_j], -1)]
    t_j, t_j1 = j, j1                                               # inner (hole) wall (-r)
    b_j, b_j1 = bi + j, bi + j1
    F += [np.stack([b_j, t_j1, b_j1], -1), np.stack([b_j, t_j, t_j1], -1)]
    A, B, C, D = bi + j, bo + j, bo + j1, bi + j1                   # bottom (-z)
    F += [np.stack([A, C, B], -1), np.stack([A, D, C], -1)]
    faces = np.concatenate(F)
    info = dict(order=order, pal=pal[order], level_z=[T + n * a.level_step for n in range(k)])
    return verts, faces, info


def hex_(c):
    return "#%02X%02X%02X" % tuple(int(v) for v in c)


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
    ap.add_argument("--colors", type=int, default=0,
                    help="with --cover: posterise into N flat colours and write one label STL per colour "
                         "(for multi-colour printers, e.g. Bambu X1C + AMS = 4)")
    ap.add_argument("--single", action="store_true",
                    help="with --cover --colors N: write ONE solid STL (stepped relief; colour by filament "
                         "changes at the level heights) instead of separate parts")
    ap.add_argument("--level-step", type=float, default=0.36, help="height of each colour level, mm")
    ap.add_argument("--row-step", type=float, default=0.12, help="radial mesh step over the label, mm")
    ap.add_argument("--border", type=float, default=0.8, help="dark border ring width on the label, mm")
    ap.add_argument("--cover-pad", type=float, default=0.06,
                    help="with --colors: extra border around the cover so a circular label doesn't clip it")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)

    # body
    bv, bf = revolve(body_profile(a), a.segments)
    ok, vol = check_mesh(bv, bf)
    write_stl(os.path.join(a.out, "vinyl_body.stl"), bv, bf, "vinyl_body")
    print(f"body : {len(bf):>8} tris  watertight={ok}  volume={vol/1000:.1f} cm3")

    # one-piece version
    if a.cover and a.colors and a.single:
        labels, pal, prev = posterize(a.cover, a.img_size, a.colors, a.cover_pad)
        sv, sf, info = single_piece_mesh(labels, pal, a)
        ok3, vol3 = check_mesh(sv, sf)
        if vol3 < 0:
            sf = sf[:, ::-1].copy()
        write_stl(os.path.join(a.out, "vinyl_single_piece.stl"), sv, sf, "vinyl_single")
        lines = [f"single piece: {len(sf)} tris watertight={ok3} volume={abs(vol3)/1000:.1f} cm3",
                 f"bbox mm: {np.round(sv.min(0),2)} -> {np.round(sv.max(0),2)}",
                 "Filament plan (bottom to top):",
                 f"  0.00 - {info['level_z'][0]:.2f} mm : {hex_(info['pal'][0])}  (body, grooves, darkest tone)"]
        for n in range(1, len(info["pal"])):
            lines.append(f"  colour change at Z={info['level_z'][n-1]:.2f} mm -> {hex_(info['pal'][n])}"
                         f"  (prints up to {info['level_z'][n]:.2f} mm)")
        open(os.path.join(a.out, "colour_change_plan.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return

    # multi-colour label (one STL per filament)
    if a.cover and a.colors:
        for old in os.listdir(a.out):
            if old.startswith("vinyl_label"):
                os.remove(os.path.join(a.out, old))
        labels, pal, prev = posterize(a.cover, a.img_size, a.colors, a.cover_pad)
        prev.save(os.path.join(a.out, "label_preview.png"))
        parts = colour_part_meshes(labels, a.colors, a)
        lines = []
        allv = []
        # order parts light -> dark for readability
        order = np.argsort([-(p @ [0.299, 0.587, 0.114]) for p in pal.astype(float)])
        for n, c in enumerate(order, 1):
            v, f = parts[c]
            ok2, vol2 = check_mesh(v, f)
            fn = f"vinyl_label_color{n}.stl"
            write_stl(os.path.join(a.out, fn), v, f, fn)
            lines.append(f"{fn}: {hex_(pal[c])}  ({vol2/1000:.2f} cm3, watertight={ok2})")
            allv.append(v)
        open(os.path.join(a.out, "filament_palette.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        bb = np.concatenate([bv] + allv)
        print("bbox mm:", np.round(bb.min(0), 2), "->", np.round(bb.max(0), 2))
        return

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
