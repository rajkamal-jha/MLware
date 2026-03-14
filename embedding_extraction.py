import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import clip

# -----------------------------
# 1. Device setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# 2. Load CLIP model
# ViT-B/32 outputs 512-dim embeddings
# -----------------------------
model, preprocess = clip.load("ViT-B/32", device=device)

model.eval()

# -----------------------------
# 3. Dataset paths
# -----------------------------
FRAME_ROOT = "frames/test"
EMB_ROOT = "embeddings_clip/test"

os.makedirs(EMB_ROOT, exist_ok=True)

video_folders = sorted(
    os.listdir(FRAME_ROOT),
    key=lambda x: int(x.split("_")[1])
)

# -----------------------------
# 4. Helper: numeric frame sorting
# -----------------------------
def numeric_sort(frames):
    return sorted(frames, key=lambda x: int(x.split("_")[1].split(".")[0]))

# -----------------------------
# 5. Batch image loader
# -----------------------------
def load_batch(paths):

    images = []

    for p in paths:
        img = Image.open(p).convert("RGB")
        img = preprocess(img)
        images.append(img)

    return torch.stack(images)

# -----------------------------
# 6. Embedding extraction
# -----------------------------
def extract_embeddings(video_list):

    batch_size = 256  # CLIP handles larger batches well

    with torch.no_grad():

        for video in tqdm(video_list):

            video_path = os.path.join(FRAME_ROOT, video)

            frames = numeric_sort(os.listdir(video_path))

            frame_paths = [
                os.path.join(video_path, f) for f in frames
            ]

            video_embeddings = []

            for i in range(0, len(frame_paths), batch_size):

                batch_paths = frame_paths[i:i+batch_size]

                batch = load_batch(batch_paths).to(device)

                feats = model.encode_image(batch)

                feats = feats / feats.norm(dim=-1, keepdim=True)

                feats = feats.cpu().numpy()

                video_embeddings.append(feats)

            video_embeddings = np.concatenate(video_embeddings)

            save_path = os.path.join(EMB_ROOT, f"{video}.npy")

            np.save(save_path, video_embeddings)

            print(video, "shape:", video_embeddings.shape)

# -----------------------------
# 7. RUN
# -----------------------------
print("\nExtracting CLIP embeddings...\n")

extract_embeddings(video_folders)

print("\nAll CLIP embeddings saved.")