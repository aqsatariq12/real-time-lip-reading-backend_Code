# import cv2
# import mediapipe as mp

# def detect_lips(frame):
#     mp_face_mesh = mp.solutions.face_mesh
#     face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

#     results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

#     if results.multi_face_landmarks:
#         return results.multi_face_landmarks[0]
#     return None
