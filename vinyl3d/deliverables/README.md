# Deliverables

## 1. normal_vinyl/  (display record, Natural Wonder cover, 150 mm)
| File | Use |
|---|---|
| `normal_vinyl_body.step` | Parametric solid: revolved profile, 26 grooves, 6 track gaps, rim lip, 7.24 mm hole, label pocket. Open in Fusion / SolidWorks / FreeCAD / Onshape. |
| `normal_vinyl_label_blank.step` | 84 mm x 0.8 mm label disc (flat). |
| `normal_vinyl_assembly.step` | Both parts as a named, coloured assembly. |
| `normal_vinyl_colour.3mf` | Body + 4 colour label parts as meshes, mm units, colours kept. The artwork only exists as mesh data (a photo cannot be a STEP solid). Imports straight into Bambu Studio as multi-part. |
| `label_preview.png`, `filament_palette.txt` | What it should look like / filament colours (#DEDCCC, #90856C, #604D3B, #180F0E). |

Regenerate / change dimensions: `source/make_vinyl.py` (mesh) and `source/export_cad.py` (STEP + 3MF; needs `pip install cadquery`).

## 2. playable_7in/  (EXPERIMENTAL lo-fi playable 7", 45 rpm)
* `source/make_playable_7in.py` turns ANY audio file into a printable record.
* `demo_scale.stl` is a 12 s test-scale record built with it (104 MB, zipped here).
* `demo_scale_simulated_playback.wav` is what a virtual stylus + RIAA phono stage "hears" from the mesh.

**"I Just Called to Say I Love You" is not included** - it is copyrighted and I have no audio of it. Supply your own copy:

    python3 source/make_playable_7in.py --audio song.mp3 --out ijctsily_7in.stl            # whole song, ~720 MB STL
    python3 source/make_playable_7in.py --audio song.mp3 --start 0 --duration 60 --out clip.stl   # 60 s clip, ~190 MB

Needs numpy + ffmpeg. A full 4:16 track runs from r=84 mm to r=34 mm (192 turns), ~80 s to build.
Every build self-checks: watertight mesh, groove read-back, and a virtual-stylus correlation (0.99+ on the demo).

### Honest limits
* Mesh files with millions of micro-facets cannot be STEP; the editable form of the playable record is the Python generator (every dimension is a parameter) + STL.
* Audio only survives if the printer places the groove to roughly <= 10 um. Simulated: 5 um error -> corr 0.98, 10 um -> 0.96, 25 um -> 0.85, 50 um (typical resin pixel) -> unusable.
* Sound is telephone-band (about 150 Hz - 1.8 kHz), mono, noisy.
* 177.8 mm does NOT fit any resin printer on the Rutgers list (Form 3B/4 ~145 mm, Jupiter SE 156 mm wide). Only the FDM machines are big enough, and FDM is ~10-40x too coarse. Use an outside large-format, high-accuracy resin/PolyJet service.
* Never test an unproven print on a good cartridge.
