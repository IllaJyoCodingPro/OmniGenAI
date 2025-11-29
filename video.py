import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request, send_file
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Initialize Mediapipe Selfie Segmentation
mp_selfie_segmentation = mp.solutions.selfie_segmentation
segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

def remove_video_background(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = segmentation.process(frame_rgb)

        # Create a mask
        mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255  # Binary mask

        # Smooth the mask using Gaussian blur
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Apply mask to the frame
        fg = cv2.bitwise_and(frame, frame, mask=mask)

        # Set background color (black)
        bg = np.zeros_like(frame)

        # Combine foreground and background
        final_frame = np.where(mask[..., None] == 255, fg, bg)

        out.write(final_frame.astype(np.uint8))  # Ensure correct data type

    cap.release()
    out.release()

@app.route("/")
def index():
    return render_template("video.html")

@app.route("/process_video", methods=["POST"])
def process_video():
    if "video" not in request.files:
        return "No file uploaded", 400

    video_file = request.files["video"]
    input_path = os.path.join(UPLOAD_FOLDER, video_file.filename)
    output_path = os.path.join(PROCESSED_FOLDER, "output.mp4")

    video_file.save(input_path)
    remove_video_background(input_path, output_path)

    return send_file(output_path, mimetype="video/mp4")

if __name__ == "__main__":
    app.run(debug=True)
