import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
)

landmarker = HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

print("Kamera aktif! Coba angkat 2 jari (✌️) ke depan kamera.")

start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    frame_timestamp_ms = int((time.time() - start_time) * 1000)

    results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

    peace_detected = False

    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            lm = hand_landmarks

            telunjuk_naik = lm[8].y < lm[6].y
            tengah_naik = lm[12].y < lm[10].y
            manis_turun = lm[16].y > lm[14].y
            kelingking_turun = lm[20].y > lm[18].y

            if telunjuk_naik and tengah_naik and manis_turun and kelingking_turun:
                peace_detected = True

            for landmark in lm:
                h, w, _ = frame.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), cv2.FILLED)


    if peace_detected:
        frame = cv2.GaussianBlur(frame, (81, 81), 0)
        cv2.putText(
            frame,
            "FOTO KITA BLUR...",
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            3,
        )

    cv2.imshow("Tren Foto Kita Blur - Python Edition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()