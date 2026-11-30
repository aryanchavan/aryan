# Natural Wonder - ONE-PIECE print (no separate parts)

`vinyl_single_piece.stl` is a single watertight solid: grooved 150 mm disc with the
cover built into the 84 mm centre as a 4-level stepped relief (3.48 mm tall overall).
Colour comes from filament changes at set heights, so nothing has to be assembled.

## Filament plan (add colour changes at these heights)
| Z (mm) | Filament |
|---|---|
| 0 - 2.40 | near-black `#180F0E` (whole body + grooves + darkest tone) |
| change at 2.40 | brown `#604D3B` |
| change at 2.76 | tan `#90856C` |
| change at 3.12 | cream `#DEDCCC` (top level, prints to 3.48) |

In Bambu Studio / PrusaSlicer: slice, drag the layer slider to the first layer ABOVE each Z
above and right-click -> *Add colour change*. 0.12 mm layers (the 0.36 mm level steps are
exact multiples). Works on a single-extruder printer (pause + swap), AMS not required.
Expected look: `expected_look.png`. Regenerate: see the command in `colour_change_plan.txt`'s
folder README or run
    python3 make_vinyl.py --cover art/natural_wonder_cover.png --colors 4 --single \
        --label-diameter 84 --label-segments 1440 --out output_single
