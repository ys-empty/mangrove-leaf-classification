
import os
from flask import Flask, render_template, request, jsonify

# Lokasi folder utama proyek
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Konfigurasi Flask
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Lokasi model
MODEL_DIR = os.path.join(BASE_DIR, "models")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "status": "success",
        "message": "Backend MangroveAI berhasil dijalankan!"
    })


if __name__ == "__main__":
    app.run(debug=True)
