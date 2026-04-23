import os
import webbrowser
import threading
from flask import Flask, render_template, request, jsonify
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import pandas as pd

app = Flask(__name__)

disease_info = pd.read_csv('info/disease_info.csv', encoding='cp1252')
supplement_info = pd.read_csv('info/supplement_info.csv', encoding='cp1252')

disease_info.columns = [col.strip().lower().replace(" ", "_") for col in disease_info.columns]
supplement_info.columns = [col.strip().lower().replace(" ", "_") for col in supplement_info.columns]

class PlantDiseaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(224 * 224 * 3, len(disease_info))

    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

model = PlantDiseaseModel()
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output).item()

    return pred % len(disease_info)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    os.makedirs('static/uploads', exist_ok=True)
    file_path = os.path.join('static/uploads', file.filename)
    file.save(file_path)

    pred = predict(file_path)

    title = disease_info['disease_name'][pred]
    desc = disease_info['description'][pred]
    prevent = disease_info['possible_steps'][pred]

    return render_template(
        'submit.html',
        title=title,
        desc=desc,
        prevent=prevent,
        image_url="#"
    )

# 🔥 AUTO OPEN BROWSER FUNCTION
def open_browser():
    webbrowser.open("http://127.0.0.1:5000")

if __name__ == '__main__':
    threading.Timer(1, open_browser).start()
    app.run(debug=True)
    
    
    
    



    
    

    




    

    


    

    