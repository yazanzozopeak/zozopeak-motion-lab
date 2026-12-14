# Motion Lab — Color-Coded Optical Flow for Local Videos
[العربية](README.ar.md)

Draw direction-colored motion arrows and write per-frame counts to CSV. The four-color legend is visible in the video. Up = red, down = blue, right = green, left = yellow. Diagonal arrows keep their angle; color follows the larger axis, with ties colored horizontally.

## Real-world example: a train approaching on a bridge

![Train on a bridge with colored motion arrows and a direction legend](Train-Direction-Preview.jpg)

The bridge region was selected by hand to exclude street traffic. The arrows show tracked image features, not object identification. Frame from [Jomin Thach's original footage on Pexels](https://www.pexels.com/video/urban-train-crossing-elevated-bridge-in-city-36192482/), cropped in time and annotated by ZoZoPeaK. The original video is not bundled.

## Reproduce the four directions

![Four direction colors from a reproducible synthetic motion test](motion-preview.png)

```bash
python -m pip install -r requirements.txt
mkdir out
python motion_color.py input.mp4 out/annotated.mp4 out/measurements.csv
python -m unittest -v
```

Optional region: `--roi X Y W H` (pixels from the top-left) and `--min-motion 0.38` for subtle movement. Use constant-frame-rate video for regular timestamps. The initial frame establishes the baseline. The output is silent. This tracks estimated image-feature motion, not object identity, world speed, or camera compensation. The preview uses synthetic imagery; live stock footage is not included in this repository.

## Files

- [Analyzer](motion_color.py): command-line tool.
- [Unit tests](test_motion_color.py): optical-flow directions and four-color legend.
- [CLI integration tests](test_motion_cli.py): generated MP4 fixtures, decoded output, CSV timing, false motion on static footage, and overwrite protection.
- [Dependencies](requirements.txt): Python packages.
- [Arabic guide](README.ar.md): translated usage context.

## Keep inputs and outputs separate

Place real input videos outside the repository. Put generated overlays and CSVs in the ignored `out/` directory. Keep only reviewed, credited or synthetic examples in the repo. Run the complete test suite with `python -m unittest -v`.