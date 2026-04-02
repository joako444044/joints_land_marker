import os
import cv2
import mediapipe
import sys

detect_pose = mediapipe.solutions.pose
drawer = mediapipe.solutions.drawing_utils
pose_config = detect_pose.Pose(min_detection_confidence = 0.5, min_tracking_confidence = 0.5)
style = mediapipe.solutions.drawing_styles

video = cv2.VideoCapture(0)

def video_run():
    while (True):
        flag,frame = video.read()
        if (not flag):
            print("hubo un error al mostrar el video: ln 15")
            continue

        frame.flags.writeable = False
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        data_frame = pose_config.process(frame)
        frame.flags.writeable = True
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        drawer.draw_landmarks(frame, data_frame.pose_landmarks, detect_pose.POSE_CONNECTIONS, landmark_drawing_spec = style.get_default_pose_landmarks_style())
        cv2.imshow("video", frame)

        if (cv2.waitKey(30) == 32):
            break
video_run()
video.release()
cv2.destroyAllWindows()
sys.exit(0)

