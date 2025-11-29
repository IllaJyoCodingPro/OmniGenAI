from flask import Blueprint,  Flask, render_template, request, redirect, url_for, session, jsonify, send_file, send_from_directory, render_template
from gtts import gTTS
import time
import os
import re
import pdfplumber
import docx
import io
from rembg import remove
from deep_translator import GoogleTranslator
from flask_cors import CORS
import shutil
from werkzeug.utils import secure_filename
from transformers import pipeline
import google.generativeai as genai
from PIL import Image, ImageEnhance
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BlipProcessor, BlipForConditionalGeneration
import torch
import requests
import cv2
import numpy as np

# *Fix: Initialize Flask App*
app = Flask(_name_)
# ✅ Define the Blueprint correctly
image_bp = Blueprint('image', _name_, template_folder="templates")
CORS(app)  # Enable Cross-Origin Resource Sharing

# Replace this with your Hugging Face API Key
API_KEY = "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"
API_URL = "https://api-inference.huggingface.co/models/runwayml/stable-diffusion-v1-5"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}"
}
def generate_image(prompt):
    """
    Generates a high-quality image using Stable Diffusion API.
    Returns the file path of the saved image.
    """
    if not prompt or not isinstance(prompt, str) or prompt.strip() == "":
        return None, "Invalid or empty prompt."

    payload = {"inputs": prompt}
    retries = 5  # Maximum retry attempts
    wait_time = 10  # Initial wait time in seconds

    for attempt in range(retries):
        try:
            response = requests.post(HF_API_URL, headers=HEADERS, json=payload)

            if response.status_code == 200:
                image_path = "static/generated_image.png"
                with open(image_path, "wb") as file:
                    file.write(response.content)
                return image_path, None  # Return the image path and no error

            elif response.status_code == 503:  # Model still loading
                print(f"⏳ Model is loading... Retrying in {wait_time} seconds... (Attempt {attempt + 1}/{retries})")
                time.sleep(wait_time)
                wait_time += 5  # Increase wait time for next attempt

            else:
                return None, f"❌ Error: {response.status_code} - {response.text}"

        except requests.RequestException as e:
            print(f"❌ Network error: {e}")
            time.sleep(wait_time)

    return None, "❌ Failed to generate image after multiple attempts."

# Ensure 'uploads' and 'output' directories exist
A = "uploads"
B = "output"
os.makedirs(A, exist_ok=True)
os.makedirs(B, exist_ok=True)

# Dictionary of available effects
EFFECTS = {
    "sketch": lambda img: cv2.cvtColor(cv2.divide(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                                  255 - cv2.GaussianBlur(255 - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                                                         (21, 21), 0), scale=256),
                                       cv2.COLOR_GRAY2BGR),
    "watercolor": lambda img: cv2.stylization(cv2.bilateralFilter(img, 9, 75, 75), sigma_s=150, sigma_r=0.25),
    "hd": lambda img: cv2.filter2D(img, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])),
    "oil_painting": lambda img: cv2.xphoto.oilPainting(img, 7, 1),
    "neon_glow": lambda img: cv2.addWeighted(img, 0.7, cv2.cvtColor(cv2.Canny(img, 100, 200), cv2.COLOR_GRAY2BGR), 0.3, 0),
    "3d_effect": lambda img: cv2.merge((img[:, :, 0], img[:, :, 1], np.roll(img[:, :, 2], 10, axis=1))),
    "cartoon": lambda img: cv2.bitwise_and(cv2.bilateralFilter(img, 9, 250, 250),
                                           cv2.bilateralFilter(img, 9, 250, 250),
                                           mask=cv2.adaptiveThreshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 255,
                                                                      cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9))
}

# Load BLIP model (Image Captioning)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("cuda" if torch.cuda.is_available() else "cpu")

# Create an uploads folder
C = "uploads"
if not os.path.exists(C):
    os.makedirs(C)

UPLOADFOLDER = "static/uploads"
RESULTFOLDER = "static/results"
os.makedirs(UPLOADFOLDER, exist_ok=True)
os.makedirs(RESULTFOLDER, exist_ok=True)

app.config["UPLOADFOLDER"] = UPLOADFOLDER
app.config["RESULTFOLDER"] = RESULTFOLDER

# Set Gemini API Key (Replace with your actual API key)
GEMINI_API_KEY = "AIzaSyAtvnpLf53rwoknOfVEWySkjz0UtFn3lOs"
genai.configure(api_key=GEMINI_API_KEY)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route('/')
@app.route('/imagegeneration')
def imagegeneration():
    return render_template('imagegeneration.html')

@app.route('/text_to_image')
def text_to_image():
    return render_template('text_to_image.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get("prompt")

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    image_path = generate_image(prompt)

    if image_path:
        return jsonify({"image_url": image_path})
    else:
        return jsonify({"error": "Image generation failed"}), 500

@app.route('/image_to_image')
def image_to_image():
    return render_template('image_to_image.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handles image upload and effect application."""
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded!"}), 400

    file = request.files['image']
    effect = request.form.get("effect")

    if file.filename == '' or effect not in EFFECTS:
        return jsonify({"error": "Invalid input!"}), 400

    img_path = os.path.join(A, file.filename)
    file.save(img_path)

    img = cv2.imread(img_path)
    if img is None:
        return jsonify({"error": "Invalid image file!"}), 400

    processed_img = EFFECTS[effect](img)
    output_path = os.path.join(B, "processed_" + file.filename)
    cv2.imwrite(output_path, processed_img)

    return send_file(output_path, mimetype='image/jpeg')

@app.route('/image_to_text', methods=['GET', 'POST'])
def image_to_text():
    return render_template('image_to_text.html')

@app.route('/upload_text', methods=['POST'])  # ✅ Renamed Route
def upload_text():
    """Handle image upload and return a generated caption."""
    if 'image' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['image']
    file_path = os.path.join(C, file.filename)
    file.save(file_path)

    # Generate caption
    image = Image.open(file_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(model.device)

    output = model.generate(**inputs)
    caption = processor.batch_decode(output, skip_special_tokens=True)[0]

    return jsonify({"caption": caption})

@app.route('/background', methods=['GET', 'POST'])
def background():
    return render_template('background.html')

@app.route("/remove_bg", methods=["POST"])
def remove_background():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = request.files["image"]
    if image.filename == "":
        return jsonify({"error": "No selected image"}), 400

    filename = secure_filename(image.filename)
    input_path = os.path.join(app.config["UPLOADFOLDER"], filename)
    output_path = os.path.join(app.config["RESULTFOLDER"], f"no_bg_{filename}")

    image.save(input_path)

    # Remove background
    with open(input_path, "rb") as file:
        input_image = file.read()
    output_image = remove(input_image)

    # Convert to PIL Image
    img = Image.open(io.BytesIO(output_image)).convert("RGBA")

    # Apply brightness/contrast enhancement
    brightness = float(request.form.get("brightness", 1.0))
    contrast = float(request.form.get("contrast", 1.0))
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(brightness)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(contrast)

    # Save result as transparent PNG
    img.save(output_path, format="PNG")

    return jsonify({"image_url": output_path})

@app.route("/download/<filename>")
def download_file(filename):
    file_path = os.path.join(app.config["RESULTFOLDER"], filename)
    return send_file(file_path, as_attachment=True)

@app.route('/hand')
def hand():
    return render_template('hand.html')

def allowed_file(filename):
    """Check if the uploaded file is an allowed image format"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def process_handwriting_with_gemini(image_path):
    """Send image to Gemini 1.5 API for handwriting recognition"""
    try:
        # Open image using PIL
        with open(image_path, "rb") as img_file:
            image_data = img_file.read()

        image = Image.open(io.BytesIO(image_data))

        # Use Gemini 1.5 with a text prompt
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(["Extract the text from this handwritten note.", image])

        # Extract and return the text response
        extracted_text = response.text.strip()
        return extracted_text
    except Exception as e:
        return f"Error: {str(e)}"

@app.route("/", methods=["GET", "POST"])
def hand_index():
    if request.method == "POST":
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded!"})

        file = request.files["file"]
        if file.filename == "" or not allowed_file(file.filename):
            return jsonify({"error": "Invalid file format! Use PNG, JPG, or JPEG."})

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)

        extracted_text = process_handwriting_with_gemini(file_path)

        return jsonify({"text": extracted_text, "image_url": file_path})


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory("static", filename)

if _name_ == '_main_':
    app.run(debug=True)