import os
import cv2
import numpy as np
from tqdm import tqdm

# -----------------------------
# Paths
# -----------------------------
FRAME_ROOT = "frames/test"
FLOW_ROOT  = "flow_features/test"
os.makedirs(FLOW_ROOT, exist_ok=True)

# -----------------------------
# Numeric frame sorting
# Handles frame_0, frame_1, frame_10 correctly
# -----------------------------
def numeric_sort(frames):
    return sorted(frames, key=lambda x: int(x.replace("frame_", "").replace(".jpg", "")))

# -----------------------------
# Compute optical flow between two frame paths
# Returns 3 numbers:
#   mean_magnitude  — how much total motion happened
#   mean_flow_x     — average horizontal motion direction
#   mean_flow_y     — average vertical motion direction
# -----------------------------
def compute_flow_between(path_i, path_j):
    img_i = cv2.imread(path_i, cv2.IMREAD_GRAYSCALE)
    img_j = cv2.imread(path_j, cv2.IMREAD_GRAYSCALE)

    if img_i is None or img_j is None:
        return np.zeros(3, dtype=np.float32)

    # resize small for speed — 80x80 is enough for motion summary
    img_i = cv2.resize(img_i, (80, 80))
    img_j = cv2.resize(img_j, (80, 80))

    flow = cv2.calcOpticalFlowFarneback(
        img_i, img_j, None,
        pyr_scale=0.5,
        levels=2,
        winsize=9,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0
    )

    flow_x = flow[..., 0]
    flow_y = flow[..., 1]

    mean_mag = np.mean(np.sqrt(flow_x**2 + flow_y**2))
    mean_x   = flow_x.mean()
    mean_y   = flow_y.mean()

    return np.array([mean_mag, mean_x, mean_y], dtype=np.float32)


# -----------------------------
# For each video:
# Compute flow between ALL pairs of frames
# Save as dict: key=(i,j), value=flow_features (3,)
#
# We save per-frame flow computed against each other frame
# Storage: video_x.npz with keys "i_j" for each pair
#
# BUT storing all pairs is too much memory
# Instead we store per-frame "signature":
# For each frame, compute flow against frame+1, frame+2, frame+4, frame+8
# This gives us a flow signature per frame
# During training we look up flow(i,j) by combining signatures
# -----------------------------

# Actually simplest approach for 5 hours:
# Store flow between consecutive frames only (frame_k vs frame_k+1)
# Then during pair feature construction, approximate flow(i,j)
# as sum of consecutive flows from i to j
# This is fast to compute and store

def extract_video_flow(video):
    video_path = os.path.join(FRAME_ROOT, video)
    frames     = numeric_sort(os.listdir(video_path))
    n          = len(frames)

    if n < 2:
        return None

    # flow[k] = optical flow from frame k to frame k+1
    # shape: (n-1, 3)
    flow_seq = []

    for k in range(n - 1):
        path_i = os.path.join(video_path, frames[k])
        path_j = os.path.join(video_path, frames[k + 1])
        f      = compute_flow_between(path_i, path_j)
        flow_seq.append(f)

    return np.array(flow_seq, dtype=np.float32)  # shape (n-1, 3)


# -----------------------------
# Run extraction for all train videos
# Skips already processed videos
# -----------------------------
video_folders = sorted(
    os.listdir(FRAME_ROOT),
    key=lambda x: int(x.split("_")[1])
)

print(f"Extracting flow features for {len(video_folders)} videos...")

for video in tqdm(video_folders):
    save_path = os.path.join(FLOW_ROOT, f"{video}.npy")

    if os.path.exists(save_path):
        continue

    flow_seq = extract_video_flow(video)

    if flow_seq is not None:
        np.save(save_path, flow_seq)

print("Done. Flow features saved to flow_features/train/")
print(f"Example shape: {np.load(os.path.join(FLOW_ROOT, video_folders[0] + '.npy')).shape}")