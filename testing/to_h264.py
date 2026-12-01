"""Re-encode a video to H.264 (yuv420p, faststart) so it plays in browsers and the Cloud Console preview.

    python to_h264.py output/CircularNet_SegM_432_v1/v3/v3_detected.mp4      # replaces the file in place
    python to_h264.py in.mp4 --out out.mp4
"""
import argparse, os
from pathlib import Path
import av

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--out", default=None, help="output path (default: replace the input file)")
ap.add_argument("--crf", type=int, default=23, help="quality: lower = better and bigger (18-28 is normal)")
args = ap.parse_args()

src = Path(args.video)
dst = Path(args.out) if args.out else src.with_suffix(".h264.tmp.mp4")

with av.open(str(src)) as inp, av.open(str(dst), "w", options={"movflags": "+faststart"}) as out:
    vin = inp.streams.video[0]
    vout = out.add_stream("libx264", rate=vin.average_rate or 25)
    vout.width, vout.height = vin.codec_context.width, vin.codec_context.height
    vout.pix_fmt = "yuv420p"
    vout.options = {"crf": str(args.crf), "preset": "medium"}
    n = 0
    for frame in inp.decode(vin):
        for packet in vout.encode(frame.reformat(format="yuv420p")):
            out.mux(packet)
        n += 1
    for packet in vout.encode():
        out.mux(packet)

if not args.out:
    os.replace(dst, src)
    dst = src
print(f"H.264 video written: {dst}  ({n} frames, {dst.stat().st_size / 1e6:.1f} MB)")
