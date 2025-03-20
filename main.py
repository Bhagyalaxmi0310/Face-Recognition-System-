import cv2
import numpy as np
import face_recognition
import os
import dlib
import mysql.connector
import time
import pygame
import io
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

# Initialize pygame for sound feedback
pygame.mixer.init()
click_sound = pygame.mixer.Sound("camera_click.wav")

# MySQL Database Connection
try:
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="face_recognition"
    )
    cursor = conn.cursor()
except mysql.connector.Error as err:
    print(f"❌ Database Connection Error: {err}")
    exit()

# Load face detection model
face_detector = dlib.get_frontal_face_detector()

# Load gender detection model
gender_net = cv2.dnn.readNetFromCaffe("models/gender_deploy.prototxt", "models/gender_net.caffemodel")

# Gender labels
gender_list = ["Female", "Male"]

# Load known faces
def load_known_faces(directory):
    known_faces, known_names = [], []
    if not os.path.exists(directory):
        print(f"⚠️ Warning: Directory '{directory}' does not exist.")
        return known_faces, known_names
    
    for filename in os.listdir(directory):
        image_path = os.path.join(directory, filename)
        image = face_recognition.load_image_file(image_path)
        encoding = face_recognition.face_encodings(image)
        if encoding:
            known_faces.append(encoding[0])
            known_names.append(os.path.splitext(filename)[0])
    return known_faces, known_names

known_faces, known_names = load_known_faces("known_faces")

# Preprocess face before feeding into gender model
def preprocess_face(face_roi):
    face_roi = cv2.resize(face_roi, (227, 227))
    blob = cv2.dnn.blobFromImage(face_roi, 1.0, (227, 227), (78.426, 87.768, 114.895), swapRB=False)
    return blob

# Predict gender
def predict_gender(face_roi):
    blob = preprocess_face(face_roi)
    gender_net.setInput(blob)
    gender_preds = gender_net.forward()
    gender = gender_list[gender_preds[0].argmax()]
    return gender

# Send email notification with image attachment
def send_email_notification(name, gender, frame):
    # Email configuration
    sender_email = "here add the sender mail"  # Replace with your email
    sender_password = "enter the passcode after generated"  # Replace with your email password
    receiver_email = "here add the receiver mail"  # Replace with the recipient's email

    # Create the email
    subject = f"New Selfie Captured: {name}"
    body = f"A new selfie has been captured for {name} ({gender})."

    # Convert the frame to an image file
    _, buffer = cv2.imencode('.png', frame)
    image_data = buffer.tobytes()

    # Create the email message
    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = subject

    # Attach the body text
    message.attach(MIMEText(body, "plain"))

    # Attach the image
    image_attachment = MIMEImage(image_data, name="selfie.png")
    message.attach(image_attachment)

    # Send the email
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, receiver_email, message.as_string())
        print(f"📧 Email notification sent for {name}!")
    except Exception as e:
        print(f"❌ Failed to send email notification: {e}")

# Save selfie and gender to MySQL
def save_selfie_to_db(name, gender, frame):
    timestamp = int(time.time())

    # Convert OpenCV frame to binary
    _, buffer = cv2.imencode('.png', frame)
    image_binary = io.BytesIO(buffer).getvalue()

    sql = """INSERT INTO selfies (name, gender, image, timestamp) 
             VALUES (%s, %s, %s, FROM_UNIXTIME(%s)) 
             ON DUPLICATE KEY UPDATE gender = VALUES(gender), image = VALUES(image), timestamp = VALUES(timestamp)"""
    try:
        cursor.execute(sql, (name, gender, image_binary, timestamp))
        conn.commit()
        print(f"✅ Updated {name}'s selfie and gender in database!")

        # Send email notification after saving to the database
        send_email_notification(name, gender, frame)
    except mysql.connector.Error as err:
        print(f"❌ Database Error: {err}")

# Recognize faces and predict gender
def recognize_faces(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame, model='hog')
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    detected_faces = []

    for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        face_roi = frame[top:bottom, left:right]
        
        if face_roi.size == 0:
            continue
        
        gender = predict_gender(face_roi)
        
        matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=0.35)
        face_distances = face_recognition.face_distance(known_faces, face_encoding)
        
        if True in matches:
            best_match_index = np.argmin(face_distances)
            name = known_names[best_match_index]
        else:
            name = "Unknown"

        detected_faces.append((name, gender, (top, right, bottom, left)))
    
    return detected_faces

# Main function
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return

    face_last_detected_time = {}  # Track last time a face was detected

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detected_faces = recognize_faces(frame)
        
        for name, gender, (top, right, bottom, left) in detected_faces:
            label = f"{name}, {gender}"
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Introduce a 2-second delay before capturing the selfie
            current_time = time.time()
            if name not in face_last_detected_time or (current_time - face_last_detected_time[name]) > 3:
                print(f"⏳ Waiting 2 seconds to capture image for {name}...")
                time.sleep(2)  # Delay before capturing image
                save_selfie_to_db(name, gender, frame)
                pygame.mixer.Sound.play(click_sound)
                face_last_detected_time[name] = current_time  # Update last capture time

        cv2.imshow('Face Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()