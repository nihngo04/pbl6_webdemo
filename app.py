
# app.py
import os

# ép matplotlib dùng backend không GUI để tránh Tkinter
os.environ["MPLBACKEND"] = "Agg"

# app.py
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from infer_utils import run_inference

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file part", 400

    file = request.files["file"]
    if file.filename == "":
        return "No selected file", 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)

    # chạy inference
    _, rel_vis_path, legend_items = run_inference(save_path, score_thr=0.3)

    return render_template(
        "result.html",
        input_image_path=os.path.relpath(save_path, BASE_DIR).replace("\\", "/"),
        output_image_path=rel_vis_path,
        legend_items=legend_items,   # truyền xuống template
    )




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
