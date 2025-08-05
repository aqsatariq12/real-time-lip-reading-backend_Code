import os
import cv2
import numpy as np
from preprocessing.lip_detection import detect_lips

ALIGN_FOLDER = "align_files"  # You’ll place .align files here
FRAMES_FOLDER = "extracted_frames"
OUTPUT_FOLDER = "processed_data"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def parse_align_file(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            start, end, word = line.strip().split()
            if word != "sil":  # Ignore silence
                data.append((int(start), int(end), word))
    return data

def extract_lip_regions(video_name, alignments):
    video_path = os.path.join(FRAMES_FOLDER, video_name)
    X, y = [], []

    for frame_file in sorted(os.listdir(video_path)):
        frame_number = int(frame_file.split('.')[0])
        frame_time = frame_number * 40  # 25 fps = 40ms per frame

        for (start, end, word) in alignments:
            if start <= frame_time < end:
                frame_path = os.path.join(video_path, frame_file)
                image = cv2.imread(frame_path)

                lip_points = detect_lips(image)
                if lip_points:
                    x_coords = [p[0] for p in lip_points]
                    y_coords = [p[1] for p in lip_points]

                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)

                    lips_crop = image[y_min:y_max, x_min:x_max]
                    lips_crop = cv2.resize(lips_crop, (100, 50))  # Resize to fixed size

                    X.append(lips_crop)
                    y.append(word)
                break

    return np.array(X), np.array(y)

# Process all align files
for align_file in os.listdir(ALIGN_FOLDER):
    if align_file.endswith(".align"):
        video_name = align_file.split('.')[0]
        align_path = os.path.join(ALIGN_FOLDER, align_file)

        print(f"🔄 Processing: {video_name}")
        alignments = parse_align_file(align_path)
        X, y = extract_lip_regions(video_name, alignments)

        np.save(os.path.join(OUTPUT_FOLDER, f"{video_name}_X.npy"), X)
        np.save(os.path.join(OUTPUT_FOLDER, f"{video_name}_y.npy"), y)

print("✅ Data alignment and preparation complete.")
