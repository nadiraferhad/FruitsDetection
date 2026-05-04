from flask import Flask, render_template, request, redirect, Response
import os
import cv2
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ==============================
# CONFIG
# ==============================
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB limit

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ==============================
# LOAD MODEL
# ==============================
model = YOLO("yolov8n.pt")
# 👉 replace with your fruit model:
# model = YOLO("fruit_model-4/weights/best.pt")

video_path = ""

# ==============================
# HOME PAGE
# ==============================
@app.route('/')
def home():
    return render_template('home.html')


# ==============================
# MODE SELECT
# ==============================
@app.route('/select', methods=['POST'])
def select():
    mode = request.form.get('mode')

    if mode == 'image':
        return redirect('/image')
    elif mode == 'video':
        return redirect('/video')

    return "Invalid selection"


# ==============================
# IMAGE DETECTION
# ==============================
@app.route('/image', methods=['GET', 'POST'])
def image_detect():

    if request.method == 'POST':

        file = request.files.get('file')

        if file is None or file.filename == '':
            return "No file selected"

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        results = model(filepath, conf=0.25)

        output_filename = "output_" + filename
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)

        results[0].save(filename=output_path)

        return render_template(
            'image.html',
            uploaded_image=filepath,
            output_image=output_path
        )

    return render_template('image.html')


# ==============================
# VIDEO PAGE
# ==============================
@app.route('/video')
def video():
    return render_template('video.html')


# ==============================
# UPLOAD VIDEO
# ==============================
@app.route('/upload_video', methods=['POST'])
def upload_video():
    global video_path

    print("FILES:", request.files)  # debug

    file = request.files.get('file')

    if file is None:
        return "File not received"

    if file.filename == '':
        return "No file selected"

    filename = secure_filename(file.filename)

    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(video_path)

    return render_template('video.html', stream=True)


# ==============================
# FRAME GENERATOR (LIVE DETECTION)
# ==============================
def generate_frames():
    global video_path

    cap = cv2.VideoCapture(video_path)

    while True:
        success, frame = cap.read()

        if not success:
            break

        # YOLO detection
        results = model(frame, conf=0.25)
        annotated_frame = results[0].plot()

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes +
               b'\r\n')

        cv2.waitKey(25)  # smooth playback

    cap.release()


# ==============================
# STREAM ROUTE
# ==============================
@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ==============================
# RUN
# ==============================
if __name__ == '__main__':
    app.run(debug=True)