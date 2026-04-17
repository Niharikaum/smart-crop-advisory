import numpy as np
import pickle
import requests
import sqlite3
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import json
from model import PestClassifier
from flask import session

from flask import Flask, render_template, request, redirect, session
from werkzeug.utils import secure_filename
from PIL import Image
import sqlite3

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model
model = pickle.load(open("crop_model.pkl", "rb"))

# Load disease model
from model import PestClassifier

disease_model = torch.load("model.pth", map_location="cpu", weights_only=False)
disease_model.eval()

with open("idx_to_class.json") as f:
    idx_to_class = json.load(f)

with open("pest_to_pesticides.json") as f:
    pest_solutions = json.load(f)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.route("/history")
def history():
    conn = sqlite3.connect("agriculture.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")
    rows = cursor.fetchall()

    conn.close()

    return render_template("history.html", rows=rows)

@app.route("/disease")
def disease():
    return render_template("disease.html") 

@app.route("/analytics")
def analytics():
    conn = sqlite3.connect("agriculture.db")
    cursor = conn.cursor()

    cursor.execute("SELECT result, COUNT(*) FROM predictions GROUP BY result")
    data = cursor.fetchall()

    conn.close()

    labels = []
    counts = []

    for row in data:
        labels.append(row[0])
        counts.append(row[1])

    return render_template(
        "analytics.html",
        labels=labels,
        counts=counts
    )

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = model.predict(features)

        # Save prediction to database
        conn = sqlite3.connect("agriculture.db")
        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO predictions 
        (nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, result)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (N, P, K, temperature, humidity, ph, rainfall, prediction[0]))

        conn.commit()
        conn.close()

        return render_template("index.html", result=prediction[0])

    except:
        return render_template("index.html", result="Invalid Input")
        
@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    file = request.files['image']

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Load image
        img = Image.open(filepath).convert('RGB')
        img = transform(img)
        img = img.unsqueeze(0)

        # Prediction
        outputs = disease_model(img)
        _, predicted = torch.max(outputs, 1)

        disease = idx_to_class[str(predicted.item())]

        # Get solution
        solution = pest_solutions.get(disease, "No solution available")

        return render_template(
            "disease.html",
            prediction=disease,
            solution=solution
        )

    return "Error"

@app.route("/weather")
def weather():
    return render_template("weather.html")


@app.route("/get_weather", methods=["POST"])
def get_weather():
    city = request.form["city"]

    api_key = "06bd112527b24fa6e187c8434e1f0762"

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if data["cod"] != 200:
        return render_template("weather.html", error="City not found")

    temperature = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    description = data["weather"][0]["description"]

    # Simple farmer alert logic
    if temperature > 35:
        alert = "⚠ High temperature! Irrigation recommended."
    elif humidity > 80:
        alert = "⚠ High humidity! Fungal risk possible."
    else:
        alert = "✅ Weather conditions are stable."

    return render_template(
        "weather.html",
        temperature=temperature,
        humidity=humidity,
        description=description,
        alert=alert
    )
if __name__ == "__main__":
    app.run(debug=True)