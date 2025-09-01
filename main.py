from flask import Flask, request, render_template_string
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
import os
import PIL
app = Flask(__name__)

#sfsfsfsf
CLASS_LABELS = [
    'Air Hockey',
    'Ampute Football',
    'Archery',
    'Arm Wrestling',
    'Axe Throwing',
    'Balance Beam',
    'Barell Racing',
    'Baseball',
    'Basketball',
    'Baton Twirling',
    'Bike Polo',
    'Billiards',
    'Bmx',
    'Bobsled',
    'Bowling',
    'Boxing',
    'Bull Riding',
    'Bungee Jumping',
    'Canoe Slamon',
    'Cheerleading',
    'Chuckwagon Racing',
    'Cricket',
    'Croquet',
    'Curling',
    'Disc Golf',
    'Fencing',
    'Field Hockey',
    'Figure Skating Men',
    'Figure Skating Pairs',
    'Figure Skating Women',
    'Fly Fishing',
    'Football',
    'Formula 1 Racing',
    'Frisbee',
    'Gaga',
    'Giant Slalom',
    'Golf',
    'hammer throw',
    'hang gliding',
    'harness racing',
    'high jump',
    'hockey',
    'horse jumping',
    'horse racing',
    'horseshoe pitching',
    'hurdles',
    'hydroplane racing',
    'ice climbing',
    'ice yachting',
    'jai alai',
    'javelin',
    'jousting',
    'judo',
    'lacrosse',
    'log rolling',
    'luge',
    'motorcycle racing',
    'mushing',
    'nascar racing',
    'olympic wrestling',
    'parallel bar',
    'pole climbing',
    'pole dancing',
    'pole vault',
    'polo',
    'pommel horse',
    'rings',
    'rock climbing',
    'roller derby',
    'rollerblade racing',
    'rowing',
    'rugby',
    'sailboat racing',
    'shot put',
    'shuffleboard',
    'sidecar racing',
    'ski jumping',
    'sky surfing',
    'skydiving',
    'snow boarding',
    'snowmobile racing',
    'speed skating',
    'steer wrestling',
    'sumo wrestling',
    'surfing',
    'swimming',
    'table tennis',
    'tennis',
    'track bicycle',
    'trapeze',
    'tug of war',
    'ultimate',
    'uneven bars',
    'volleyball',
    'water cycling',
    'water polo'
    ]
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = 'models/model.keras'  
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    #Dummy Model for testing the app
    model  =    Sequential([
        Dense(10, input_shape=(224, 224, 3), activation='relu'),
        Dense(3, activation='softmax')  # Assuming a 3-class classification
    ])


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(file_path, target_size=(224, 224)):  
    image = load_img(file_path, target_size=target_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)  
    return image


@app.route("/", methods=["GET", "POST"])
def upload_and_predict():
    if request.method == "POST":
        if "file" not in request.files:
            return "<p>No file part in the request.</p>"

        file = request.files["file"]

        
        if file.filename == "":
            return "<p>No selected file.</p>"

    
        if file and allowed_file(file.filename):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

     
            image = preprocess_image(file_path)
            predictions = model.predict(image)
            score = tf.nn.softmax(predictions[0])
            predicted_label = CLASS_LABELS[np.argmax(score)]
            result = f"Predicted class: {predicted_label}"

            return render_template_string("""
            <!doctype html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Result</title>
                <style>
                    body {
                        font-family: 'Arial', sans-serif;
                        background-color: #f0f8ff;
                        color: #333;
                        margin: 0;
                        padding: 0;
                        display: flex;
                        justify-content: center;
                        align-items: center;
                        height: 100vh;
                    }
                    .container {
                        text-align: center;
                        background: blue;
                        padding: 20px;
                        border-radius: 10px;
                        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                        max-width: 400px;
                        width: 100%;
                    }
                    .result {
                        font-size: 1.2em;
                        margin: 10px 0;
                        color: #4bb03a;
                    }
                    a {
                        display: inline-block;
                        margin-top: 10px;
                        padding: 10px 20px;
                        color: blue;
                        background-color: #007bff;
                        text-decoration: none;
                        border-radius: 5px;
                    }
                    a:hover {
                        background-color: #0056b3;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1 style="font-size: 2.5em; color: white; bacground-color: #87CEEB; text-align: center; font-weight: bold;">
                        Prediction Result
                    </h1>
                    <p class="result" style="color: white; font-size: 1.2em; background-color: #87CEEB; padding: 10px; border-radius: 5px;">
                        {{result}}
                    </p>

                    <a href="/" style="background-color: white; color: #007BFF; padding: 10px 20px; border: 1px solid #007BFF; border-radius: 5px; text-decoration: none; font-weight: bold;">
                        Try Again :)
                    </a>
                </div>
            </body>
            </html>
            """,    result=result)

        return "<p>Invalid file type. Only JPG and PNG files are allowed.</p>"

    # Render the upload form
    return render_template_string("""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Image Classification</title>
        <style>
            body {
                font-family: 'Arial', sans-serif;
                background-color: #f0f8ff;
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
                margin: 0;
            }
            .upload-container {
                text-align: center;
                background: blue;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                max-width: 400px;
                width: 100%;
            }
            h1 {
                font-size: 1.5em;
                margin-bottom: 20px;
                color: #333;
            }
            form {
                display: flex;
                flex-direction: column;
                gap: 15px;
            }
            input[type="file"] {
                padding: 10px;
                border: 1px solid #ccc;
                border-radius: 5px;
                background: #f9fafb;
            }
            input[type="submit"] {
                padding: 10px 15px;
                background-color: #4caf50;
                color: blue;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 1em;
            }
            input[type="submit"]:hover {
                background-color: #45a049;
            }
        </style>
    </head>
    <body>
        <div class="upload-container">
            <h1 style="font-size: 2.5em; color: white; background-color: #007BFF; padding: 10px; border-radius: 5px; text-align: center;">
                Upload an Image!
            </h1>
            <form method="POST" enctype="multipart/form-data">
                <input type="file" name="file" accept=".jpg,.jpeg,.png" required>
                <input type="submit" value="Go and Predict">
            </form>
        </div>
    </body>
    </html>
    """)

if __name__ == "__main__":
    app.run(debug=True)