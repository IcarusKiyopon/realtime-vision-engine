import cv2
import numpy as np
import onnxruntime as ort
from collections import deque

print("Booting ONNX Edge Runtime...")
ort_session = ort.InferenceSession("vision_engine.onnx")
cap = cv2.VideoCapture(0)

# Temporal smoothing buffer to kill flickering
prediction_buffer = deque(maxlen=15) 

print("Webcam Live! Put your hand inside the green square.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # The Bounding Box
    x, y, w, h = 200, 100, 250, 250
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # 1. Crop the ROI
    roi = frame[y:y+h, x:x+w]

    # 2. HSV Skin Masking (Generates a pure binary silhouette)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Clean up the mask slightly
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    resized_mask = cv2.resize(mask, (64, 64))

    # Show the user exactly what the neural network is looking at
    cv2.imshow('What the AI Sees (Pure Silhouette)', resized_mask)

    # 3. Normalize and run inference
    input_data = (resized_mask / 255.0).astype(np.float32)
    input_data = input_data.reshape(1, 1, 64, 64)

    ort_outs = ort_session.run(None, {ort_session.get_inputs()[0].name: input_data})
    raw_prediction = int(np.argmax(ort_outs[0]))

    # 4. Temporal Smoothing (Take majority vote of last 15 frames)
    prediction_buffer.append(raw_prediction)
    stable_prediction = max(set(prediction_buffer), key=prediction_buffer.count)

    # 5. Display Result
    cv2.putText(frame, f'DETECTED DIGIT: {stable_prediction}', (150, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow('Pure CV Edge Engine', frame)
    if cv2.waitKey(10) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()