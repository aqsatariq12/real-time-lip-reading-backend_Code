import os
import cv2
from preprocessing.lip_detection import detect_lips, draw_lips

# Path setup
frames_root = "test/frames"
lips_root = "test/lips"

# Ensure lips directory exists
os.makedirs(lips_root, exist_ok=True)

# Go through each video folder inside frames
for video_name in os.listdir(frames_root):
    video_path = os.path.join(frames_root, video_name)
    
    if os.path.isdir(video_path):
        output_folder = os.path.join(lips_root, video_name)
        os.makedirs(output_folder, exist_ok=True)

        for frame_file in sorted(os.listdir(video_path)):
            if frame_file.endswith(('.jpg', '.png')):
                frame_path = os.path.join(video_path, frame_file)
                image = cv2.imread(frame_path)

                if image is None:
                    print(f"Could not read {frame_path}")
                    continue

                lip_points = detect_lips(image)
                image_with_lips = draw_lips(image, lip_points)

                # Save image with lips drawn
                output_path = os.path.join(output_folder, frame_file)
                cv2.imwrite(output_path, image_with_lips)

print("✅ Lip detection on all frames completed.")
