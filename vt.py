from flask import Flask, request, render_template, jsonify
from pydub import AudioSegment
import os
import speech_recognition as sr
import yt_dlp
import ffmpeg

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route("/")
def upload_form():
    return render_template("video_to_text.html")

@app.route("/convert", methods=["POST"])
def convert_video():
    try:
        video_path = None  # Initialize variable
        if "video" in request.files and request.files["video"].filename != "":
            file = request.files["video"]
            video_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(video_path)
            print(f"✅ Video saved at: {video_path}")

        elif "youtube_url" in request.form and request.form["youtube_url"]:
            youtube_url = request.form["youtube_url"]
            print(f"🔽 Downloading video from: {youtube_url}")
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": os.path.join(UPLOAD_FOLDER, "%(title)s.%(ext)s"),
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192"
                }]
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=True)
                video_path = ydl.prepare_filename(info).replace(info["ext"], "wav")  # Get audio file
                print(f"✅ Downloaded & converted YouTube video at: {video_path}")

        else:
            return jsonify({"error": "No file or URL provided."}), 400

        if not os.path.exists(video_path):
            return jsonify({"error": "Error in downloading or processing video."}), 500

        # 🔄 Convert video to WAV audio (if not from YouTube)
        if not video_path.endswith(".wav"):
            audio_path = os.path.splitext(video_path)[0] + ".wav"
            print(f"🎵 Converting {video_path} to {audio_path}")

            try:
                audio = AudioSegment.from_file(video_path)
                audio.export(audio_path, format="wav")
                print(f"✅ Audio extracted: {audio_path}")
            except Exception as e:
                return jsonify({"error": f"Audio extraction failed: {e}"}), 500
        else:
            audio_path = video_path  # Already a WAV file from YouTube

        # 🎙 Transcribe audio
        recognizer = sr.Recognizer()
        print(f"📝 Transcribing {audio_path}...")

        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
        
        print(f"✅ Transcription: {text}")
        return jsonify({"transcription": text})

    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
