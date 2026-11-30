# scripts/p1_extract_local_video.py
# Same extraction as p1_create_raw_keypoints.py, but for video files that are
# already in data/raw_videos/ (e.g. a screen recording) instead of a YouTube URL.
#
#   python scripts/p1_extract_local_video.py                # all .mp4 in data/raw_videos
#   python scripts/p1_extract_local_video.py my_clip.mp4    # one file

import os
import sys
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Re-use the provided extractor unchanged (BlazePose, model_complexity=2, y flipped)
from scripts.p1_create_raw_keypoints import extract_3d_keypoints, RAW_VIDEO_DIR, RAW_KEYPOINT_DIR


def main():
    names = sys.argv[1:]
    paths = [os.path.join(RAW_VIDEO_DIR, n) for n in names] if names else sorted(glob(f"{RAW_VIDEO_DIR}/*.mp4"))
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        extract_3d_keypoints(path, RAW_KEYPOINT_DIR, name)


if __name__ == "__main__":
    main()
