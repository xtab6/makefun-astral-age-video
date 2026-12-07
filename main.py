"""Astral Age Sprint entry point (make.fun program/v1).

The video (video.mp4) and its 8-still sheet (keyframes.jpg) are made
before entry by make_video.py on the entrant's own machine. This program
runs in make.fun's sandbox (standard library only, no network) and hands
in the sheet: it copies keyframes.jpg to /output/entry.png and prints
that path.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    os.chmod(out, 0o644)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
