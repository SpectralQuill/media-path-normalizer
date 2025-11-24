import os
import yaml
import logging
from glob import glob
from collections import defaultdict
from media_path_normalizer import predict_normalized_path

# ------------------------------
# Load configuration
# ------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# Setup logging
os.makedirs(os.path.dirname(cfg["log_file"]), exist_ok=True)
logging.basicConfig(
    filename=cfg["log_file"],
    filemode='w',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

# ------------------------------
# File scanning
# ------------------------------
def find_media_files(include_root, exclude_folders, video_exts, subtitle_exts):
    media_files = []
    for root, dirs, files in os.walk(include_root):
        # Skip excluded directories
        if any(os.path.commonpath([root, excl]) == excl for excl in exclude_folders):
            dirs[:] = []
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in video_exts + subtitle_exts:
                abs_path = os.path.join(root, f)
                rel_path = os.path.relpath(abs_path, include_root)
                media_files.append(rel_path)
    return media_files

# ------------------------------
# Subtitle pairing
# ------------------------------
def pair_subtitles(media_files, subtitle_exts):
    """Return dict: {video_rel_path: [sub1, sub2, ...]}"""
    video_files = [f for f in media_files if os.path.splitext(f)[1].lower() not in subtitle_exts]
    subtitle_files = [f for f in media_files if os.path.splitext(f)[1].lower() in subtitle_exts]

    pairs = defaultdict(list)
    for vid in video_files:
        vid_name = os.path.splitext(os.path.basename(vid))[0].lower()
        vid_dir = os.path.dirname(vid)
        for sub in subtitle_files:
            if os.path.dirname(sub) == vid_dir and vid_name in os.path.splitext(os.path.basename(sub))[0].lower():
                pairs[vid].append(sub)
    return pairs

# ------------------------------
# Smart zero-padding
# ------------------------------
def apply_smart_padding(predicted_paths):
    """Detect max season/episode per series and pad numbers consistently."""
    series_season_episode = defaultdict(lambda: {"seasons": set(), "episodes": set()})
    
    for path in predicted_paths:
        # crude extraction: look for "Season XX" and "SXXEXX" patterns
        parts = path.split(os.sep)
        for p in parts:
            if p.lower().startswith("season "):
                try:
                    season_num = int(p.split(" ")[1])
                    series = parts[0]
                    series_season_episode[series]["seasons"].add(season_num)
                except:
                    continue
        for p in parts:
            if "S" in p and "E" in p:
                try:
                    ep_part = p.upper().split("E")
                    ep_num = int(ep_part[1][:2])
                    series = parts[0]
                    series_season_episode[series]["episodes"].add(ep_num)
                except:
                    continue

    # calculate padding
    padding = {}
    for series, se in series_season_episode.items():
        season_len = max(len(str(x)) for x in se["seasons"]) if se["seasons"] else 1
        episode_len = max(len(str(x)) for x in se["episodes"]) if se["episodes"] else 2
        padding[series] = {"season": season_len, "episode": episode_len}
    return padding

# ------------------------------
# Batch processing
# ------------------------------
def process_library():
    media_files = find_media_files(
        cfg["include_root"],
        cfg["exclude_folders"],
        cfg["video_extensions"],
        cfg["subtitle_extensions"]
    )
    logging.info(f"Found {len(media_files)} media/subtitle files.")

    subtitle_pairs = pair_subtitles(media_files, cfg["subtitle_extensions"])

    predicted_paths = {}
    for f in media_files:
        if os.path.splitext(f)[1].lower() in cfg["subtitle_extensions"]:
            continue
        pred_path = predict_normalized_path(f)
        predicted_paths[f] = pred_path

    padding = apply_smart_padding(predicted_paths.values())

    # Rename / move
    for src_rel, target_rel in predicted_paths.items():
        series = target_rel.split(os.sep)[0]
        # TODO: Apply season/episode padding to target_rel using padding[series] if necessary
        src_abs = os.path.join(cfg["include_root"], src_rel)
        target_abs = os.path.join(cfg["include_root"], target_rel)
        target_dir = os.path.dirname(target_abs)
        os.makedirs(target_dir, exist_ok=True)

        if cfg["dry_run"]:
            logging.info(f"[DRY RUN] Would move: {src_abs} -> {target_abs}")
        else:
            os.rename(src_abs, target_abs)
            logging.info(f"Moved: {src_abs} -> {target_abs}")

            # Move paired subtitles
            for sub in subtitle_pairs.get(src_rel, []):
                sub_abs = os.path.join(cfg["include_root"], sub)
                sub_target = os.path.join(target_dir, os.path.basename(sub))
                os.rename(sub_abs, sub_target)
                logging.info(f"Moved subtitle: {sub_abs} -> {sub_target}")

if __name__ == "__main__":
    process_library()
    logging.info("Batch processing complete.")
