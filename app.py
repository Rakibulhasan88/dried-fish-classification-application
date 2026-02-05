import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg19 import preprocess_input

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = 'model/vgg19_fish.h5'
UPLOAD_FOLDER = 'uploads'
# Order MUST match your training folders
CLASS_NAMES = ['Amudi', 'Ayala', 'Chanda', 'Chaplia', 'Chela', 'Chepa', 'Chingri', 'Faissa', 'Guchi', 'Kachki', 'Loitta', 'Mola', 'Poti', 'Shondori', 'Taki', 'Tengra'] 
CONFIDENCE_THRESHOLD = 85.0  # Base confidence required
GAP_THRESHOLD = 0.15         # Difference between Top 1 and Top 2 prediction

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load your model
model = load_model(MODEL_PATH)

def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    f = request.files['file']
    if f.filename == '':
        return jsonify({"error": "No file selected"})

    file_path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(file_path)

    # 1. Prediction
    prepared_img = prepare_image(file_path)
    preds = model.predict(prepared_img)[0]
    
    # 2. Get Top 2 Scores
    top_indices = preds.argsort()[-2:][::-1]
    best_idx = top_indices[0]
    second_best_idx = top_indices[1]
    
    confidence = float(preds[best_idx] * 100)
    gap = float(preds[best_idx] - preds[second_best_idx])

    # 3. Logic to catch "Unknown" images
    # If confidence is low OR the model is "confused" between two classes
    if confidence < CONFIDENCE_THRESHOLD or gap < GAP_THRESHOLD:
        fish_name = "Unidentified Object"
        status = "unknown"
    else:
        fish_name = CLASS_NAMES[best_idx]
        status = "identified"

    return jsonify({
        "fish_type": fish_name,
        "accuracy": round(confidence, 2),
        "status": status
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)