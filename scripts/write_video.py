"""Write PIL frames to an MP4 (H.264, full colour) with ffmpeg: used by scheduler_gif.py and scheduler_gif_real.py when
the output name ends in .mp4."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def write_mp4(frames, out: str, ms_per_frame: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed for .mp4 output")
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(frames):
            im.convert("RGB").save(Path(tmp) / f"f{i:05d}.png")
        fps = 1000 / ms_per_frame
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.4f}", "-i", str(Path(tmp) / "f%05d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-r", "30", "-movflags", "+faststart", out], check=True)
