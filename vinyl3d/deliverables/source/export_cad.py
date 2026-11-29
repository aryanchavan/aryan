#!/usr/bin/env python3
"""
Export the display vinyl as engineering files.

  normal_vinyl_body.step         parametric solid (revolved profile, grooves, label pocket)
  normal_vinyl_label_blank.step  flat label disc (the artwork itself is mesh data, see 3MF)
  normal_vinyl_assembly.step     body + label blank as a 2-part assembly
  normal_vinyl_colour.3mf        body + 4 colour label parts, units mm, colours preserved

Needs cadquery (STEP) + numpy.   python export_cad.py [--out DIR]
"""
import argparse, os, sys, zipfile
from types import SimpleNamespace
import numpy as np
import cadquery as cq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_vinyl as mv

HERE = os.path.dirname(os.path.abspath(__file__))


def params():
    # must match the Natural Wonder run in README.md
    return SimpleNamespace(
        diameter=150.0, thickness=2.4, hole=7.24, label_diameter=84.0, recess=0.8,
        groove_pitch=0.8, groove_depth=0.2, tracks=6, lead_in=5.0, lead_out=7.0,
        lip=0.2, lip_width=1.5, clearance=0.0)


def build_step(a, outdir):
    prof = mv.body_profile(a)
    pts = [(float(r), float(z)) for r, z in prof]
    body = (cq.Workplane("XZ").polyline(pts).close()
            .revolve(360, (0, 0, 0), (0, 1, 0)))
    z0 = a.thickness - a.recess
    label = (cq.Workplane("XY").workplane(offset=z0)
             .circle(a.label_diameter / 2 - a.clearance).circle(a.hole / 2).extrude(a.recess))
    cq.exporters.export(body, os.path.join(outdir, "normal_vinyl_body.step"))
    cq.exporters.export(label, os.path.join(outdir, "normal_vinyl_label_blank.step"))
    asm = cq.Assembly(name="vinyl")
    asm.add(body, name="body", color=cq.Color(0.08, 0.08, 0.08))
    asm.add(label, name="label_blank", color=cq.Color(0.87, 0.86, 0.80))
    asm.save(os.path.join(outdir, "normal_vinyl_assembly.step"))
    bb = body.val().BoundingBox()
    print(f"STEP body: valid={body.val().isValid()} volume={body.val().Volume()/1000:.2f} cm3 "
          f"bbox={bb.xlen:.1f}x{bb.ylen:.1f}x{bb.zlen:.1f}")
    print(f"STEP label blank: valid={label.val().isValid()} volume={label.val().Volume()/1000:.2f} cm3")


def read_stl(path):
    d = np.fromfile(path, dtype=np.uint8)[84:]
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri = np.frombuffer(d.tobytes(), dtype=rec)["v"].reshape(-1, 3)
    uniq, inv = np.unique(np.round(tri, 5), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def write_3mf(path, parts):
    """parts: list of (name, '#RRGGBB', stl_path)"""
    mats = "".join(f'<base name="{n}" displaycolor="{c}FF"/>' for n, c, _ in parts)
    objs, items = [], []
    for k, (name, col, stl) in enumerate(parts):
        v, f = read_stl(stl)
        vx = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
        tx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
        oid = k + 2
        objs.append(f'<object id="{oid}" name="{name}" type="model" pid="1" pindex="{k}">'
                    f'<mesh><vertices>{vx}</vertices><triangles>{tx}</triangles></mesh></object>')
        items.append(f'<item objectid="{oid}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><basematerials id="1">{mats}</basematerials>{"".join(objs)}</resources>'
             f'<build>{"".join(items)}</build></model>')
    ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "output_natural_wonder"))
    ap.add_argument("--out", default=os.path.join(HERE, "deliverables", "normal_vinyl"))
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    build_step(params(), o.out)
    pal = [l.split() for l in open(os.path.join(o.src, "filament_palette.txt")).read().splitlines()]
    parts = [("body", "#141414", os.path.join(o.src, "vinyl_body.stl"))]
    for n, line in enumerate(pal, 1):
        parts.append((f"label_colour{n}", line[1], os.path.join(o.src, line[0].rstrip(":"))))
    write_3mf(os.path.join(o.out, "normal_vinyl_colour.3mf"), parts)
    print("3MF written:", os.path.getsize(os.path.join(o.out, "normal_vinyl_colour.3mf")) // 1024, "KB")
