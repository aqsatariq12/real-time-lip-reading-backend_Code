import cv2
import os

def extract_frames_from_video(video_path, output_folder):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_folder, video_name)

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_num = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_filename = os.path.join(output_dir, f"{frame_num:05d}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_num += 1

    cap.release()
    print(f"Extracted {frame_num} frames from {video_name}.")

def process_all_videos(input_folder, output_folder):
    for filename in os.listdir(input_folder):
        if filename.endswith(".mpg"):
            video_path = os.path.join(input_folder, filename)
            extract_frames_from_video(video_path, output_folder)

if __name__ == "__main__":
    input_folder = "input_videos"
    output_folder = "extracted_frames"
    process_all_videos(input_folder, output_folder)
