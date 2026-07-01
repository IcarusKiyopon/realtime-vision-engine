# Real-Time Sign Language Vision Engine

A lightweight, real-time Computer Vision pipeline built in PyTorch to detect and classify sign language digits from raw pixel arrays using an edge-optimized ONNX runtime.

## Architecture
* **Model:** Custom PyTorch Convolutional Neural Network (CNN)
* **Computer Vision Pipeline:** OpenCV (Temporal Smoothing Buffer, HSV Skin Masking, Otsu's Thresholding)
* **Edge Inference:** ONNX Runtime (CPU-optimized, 60+ FPS)

## Project Structure
* `2_train_model.py`: Ingests raw `.npy` image arrays, converts them to binary silhouettes, trains the CNN, and exports the `vision_engine.onnx` graph.
* `3_app.py`: The live OpenCV edge-inference application. Applies live HSV skin-masking and temporal smoothing to a webcam feed for real-time classification.

## How to Run
1. **Prepare Data:** Download the Sign Language Digits dataset (`X.npy`, `Y.npy`) and place them in the root directory.
2. **Train the Engine:** Run `python 2_train_model.py` to compile the PyTorch architecture into an ONNX graph.
3. **Launch the App:** Run `python 3_app.py` to boot the live webcam inference engine. 

*(Note: Data and `.onnx` binary files are excluded from this repository via `.gitignore` to maintain a lightweight source tree).*