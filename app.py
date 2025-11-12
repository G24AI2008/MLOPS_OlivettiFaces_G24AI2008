from flask import Flask, render_template, request
import joblib
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

app = Flask(__name__)
model = joblib.load('savedmodel.pth')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = np.load(file)  # Assume .npy image input for simplicity
    prediction = model.predict([img.flatten()])
    return f"Predicted class: {prediction[0]}"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
