import cv2
import dlib
import os

# Load shape predictor model (adjust path if needed)
predictor_path = os.path.join("models", "shape_predictor_68_face_landmarks.dat")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# Indices for lips in 68-point model
LIPS = list(range(48, 61))

def detect_lips(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)
        points = [(landmarks.part(n).x, landmarks.part(n).y) for n in LIPS]
        return points

    return None

def draw_lips(image, points):
    if points:
        for (x, y) in points:
            cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
    return image

# TESTING THE MODULE
if __name__ == "__main__":
    test_image_path = "test/frame0.jpg"  # Update path if needed
    image = cv2.imread(test_image_path)

    if image is None:
        print("Image not found!")
    else:
        lip_points = detect_lips(image)
        image_with_lips = draw_lips(image, lip_points)

        cv2.imshow("Lips Detected", image_with_lips)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
