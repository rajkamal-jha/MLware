import cv2
import os
from tqdm import tqdm

VIDEO_FOLDER = "dataset/test"
OUTPUT_FOLDER = "frames/test"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

videos = [v for v in os.listdir(VIDEO_FOLDER) if v.endswith(".mp4")]

# Only process first 5 videos for experiment
videos = sorted(videos, key=lambda x: int(x.split("_")[1].split(".")[0]))

print("Processing videos:", videos)

def center_crop(frame):

    h, w, _ = frame.shape
    size = min(h, w)

    start_x = w // 2 - size // 2
    start_y = h // 2 - size // 2

    crop = frame[start_y:start_y+size, start_x:start_x+size]

    return crop


for video in tqdm(videos):

    video_path = os.path.join(VIDEO_FOLDER, video)
    video_name = video.split(".")[0]

    frame_folder = os.path.join(OUTPUT_FOLDER, video_name)

    # Skip if frames already extracted
    if os.path.exists(frame_folder):
        print(f"Skipping {video_name}, already processed.")
        continue

    os.makedirs(frame_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    frame_id = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # center crop
        frame = center_crop(frame)

        # resize for CNN
        frame = cv2.resize(frame, (224, 224))

        frame_path = os.path.join(frame_folder, f"frame_{frame_id}.jpg")

        cv2.imwrite(frame_path, frame)

        frame_id += 1

    cap.release()

print("Frame extraction completed.")