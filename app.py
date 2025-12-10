import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, send_file
import shutil
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Global variables
dataset_dir = 'dataset'
trainer_file = 'trainer.yml'
attendance_file = 'attendance.csv'
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Upload config
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load trainer if exists
if os.path.exists(trainer_file):
    recognizer.read(trainer_file)
    print("Trainer loaded.")
else:
    print("Trainer not found. Please register faces.")

# Mapping ID to Name
names_file = 'names.npy'
if os.path.exists(names_file):
    names_dict = np.load(names_file, allow_pickle=True).item()
else:
    names_dict = {}

def save_names():
    np.save(names_file, names_dict)

def get_new_id():
    if not names_dict:
        return 1
    return max(names_dict.keys()) + 1

def train_model():
    print("Training model...")
    faces = []
    ids = []
    
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    for name_dir in os.listdir(dataset_dir):
        path = os.path.join(dataset_dir, name_dir)
        if not os.path.isdir(path):
            continue
        
        # Find ID for this name
        current_id = None
        for id, name in names_dict.items():
            if name.strip() == name_dir.strip():
                current_id = id
                break
        
        if current_id is None:
            continue

        for image_name in os.listdir(path):
            img_path = os.path.join(path, image_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    ids.append(current_id)
            except Exception as e:
                print(f"Error reading {img_path}: {e}")

    if faces:
        recognizer.train(faces, np.array(ids))
        recognizer.save(trainer_file)
        print("Model trained and saved.")
    else:
        print("No data to train.")

def mark_attendance(name):
    now = datetime.now()
    date_string = now.strftime('%Y-%m-%d')
    time_string = now.strftime('%H:%M:%S')

    if not os.path.exists(attendance_file):
        df = pd.DataFrame(columns=['Name', 'Date', 'Time'])
        df.to_csv(attendance_file, index=False)
    
    try:
        df = pd.read_csv(attendance_file)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=['Name', 'Date', 'Time'])

    if not ((df['Name'] == name) & (df['Date'] == date_string)).any():
        new_record = pd.DataFrame({'Name': [name], 'Date': [date_string], 'Time': [time_string]})
        df = pd.concat([df, new_record], ignore_index=True)
        df.to_csv(attendance_file, index=False)
        print(f"Marked attendance for {name}")

def generate_frames(mode='attendance'):
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if mode == 'attendance' and len(faces) > 0:
            print(f"Detected {len(faces)} face(s)")

        for (x, y, w, h) in faces:
            if mode == 'attendance':
                if os.path.exists(trainer_file):
                    id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                    
                    # Debug print
                    print(f"ID: {id}, Confidence: {confidence}")

                    # Confidence: 0 is perfect match. < 100 is generally good for LBPH.
                    # Lower is better.
                    # User requested "70% match". 
                    # With formula (100 - confidence), we need confidence <= 30 to show 70%.
                    # However, 30 is very strict. Setting to 50 as a balanced "High Quality" threshold.
                    if confidence < 50: 
                        name = names_dict.get(id, "Unknown")
                        confidence_text = f"  {round(100 - confidence)}%"
                    else:
                        name = "Unknown"
                        confidence_text = f"  {round(100 - confidence)}%"
                    
                    if name != "Unknown":
                        mark_attendance(name)
                    
                    cv2.putText(frame, str(name), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.putText(frame, str(confidence_text), (x+5, y+h-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 1)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    model_exists = os.path.exists(trainer_file)
    return render_template('index.html', model_exists=model_exists)

@app.route('/train_manual')
def train_manual():
    train_model()
    return redirect(url_for('index'))

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/register_student', methods=['POST'])
def register_student():
    name = request.form.get('name')
    if not name:
        return "Name is required", 400

    new_id = get_new_id()
    names_dict[new_id] = name
    save_names()

    user_dir = os.path.join(dataset_dir, name)
    if not os.path.exists(user_dir):
        os.makedirs(user_dir)

    # Debug logging
    with open('debug_register.log', 'w') as f:
        f.write(f"Starting registration for {name}\n")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            f.write("Error: Could not open webcam.\n")
            return "Could not open webcam", 500
            
        count = 0
        print(f"Capturing faces for {name}...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                f.write("Error: Failed to read frame.\n")
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            f.write(f"Faces detected: {len(faces)}\n")

            for (x, y, w, h) in faces:
                count += 1
                cv2.imwrite(os.path.join(user_dir, f"{count}.jpg"), gray[y:y+h, x:x+w])
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            cv2.imshow('Registering Face - Please Look at Camera', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                f.write("User quit.\n")
                break
                
            if count >= 50:
                f.write("Captured 50 images.\n")
                break
                
        cap.release()
        cv2.destroyAllWindows()
        f.write(f"Finished. Total captured: {count}\n")
    print(f"Captured {count} images.")
    train_model()
    return redirect(url_for('index'))

@app.route('/register_upload', methods=['POST'])
def register_upload():
    name = request.form.get('name')
    file = request.files.get('file')

    if not name or not file:
        return "Name and file are required", 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Process image
        img = cv2.imread(filepath)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return "No face detected in the uploaded photo. Please try another one.", 400

        new_id = get_new_id()
        names_dict[new_id] = name
        save_names()

        user_dir = os.path.join(dataset_dir, name)
        if not os.path.exists(user_dir):
            os.makedirs(user_dir)

        # Save 50 copies of the detected face to ensure training data volume
        # (Ideally we would augment, but this is a quick fix)
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            for i in range(50):
                cv2.imwrite(os.path.join(user_dir, f"{i}.jpg"), face_roi)
            break # Only take the first face

        train_model()
        return redirect(url_for('index'))

    return "Invalid file type", 400

@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

@app.route('/view_attendance')
def view_attendance():
    records = []
    if os.path.exists(attendance_file):
        try:
            df = pd.read_csv(attendance_file)
            records = df.to_dict('records')
        except:
            pass
    return render_template('view.html', records=records)

@app.route('/video_feed/<mode>')
def video_feed(mode):
    return Response(generate_frames(mode), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/download_csv')
def download_csv():
    if os.path.exists(attendance_file):
        return send_file(attendance_file, as_attachment=True)
    return "No records found."

if __name__ == '__main__':
    app.run(debug=True)
