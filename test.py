from flask import Flask, request, jsonify, send_file, render_template
import cv2
import os
import numpy as np
from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_VIDEO = "static/output.mp4"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

image_files = []  # Store uploaded image paths


@app.route("/")
def index():
    return render_template("image_to_video.html")


@app.route("/upload", methods=["POST"])
def upload_image():
    global image_files

    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Save with a timestamp to avoid overwriting
    filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}"
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)
    
    image_files.append(file_path)
    
    return jsonify({"message": "Image uploaded successfully", "count": len(image_files)})


@app.route("/process_video", methods=["POST"])
def process_video():
    global image_files
    if len(image_files) < 2:
        return jsonify({"error": "At least 2 images are required"}), 400

    frame_width, frame_height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 10, (frame_width, frame_height))

    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            continue  # Skip corrupted images
        img = cv2.resize(img, (frame_width, frame_height))
        out.write(img)

    out.release()
    image_files = []  # Clear images after processing

    return send_file(OUTPUT_VIDEO, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)