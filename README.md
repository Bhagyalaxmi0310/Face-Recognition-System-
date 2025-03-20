# Face Recognition System with Gender Detection and Email Notification

##  Overview
This project is a Face Recognition System that detects and recognizes faces from a live camera feed. It predicts gender, saves selfies in a MySQL database, and sends an email notification with an image attachment.

##  Features
- Face Recognition using `face_recognition` and `dlib`
- Gender Prediction using a pre-trained DNN model
- Selfie Capture with Audio Feedback (Camera click sound)
- Automatic Storage in MySQL (`face_recognition` database)
- Email Notification with Selfie Attachment
- Real-time Processing with OpenCV

##  Technologies Used
- Python
- OpenCV (`cv2`)
- Face Recognition (`face_recognition`)
- DeepFace (`dlib`)
- MySQL (`mysql-connector-python`)
- Pygame (for sound effects)
- SMTP (for email notifications)

## Folder Structure
```
📁 Face_Recognition_System
 ┣ 📁 models
 ┃ ┣ 📄 gender_deploy.prototxt
 ┃ ┗ 📄 gender_net.caffemodel
 ┣ 📁 known_faces
 ┃ ┗ 📄 (Pre-saved images of known individuals)
 ┣ 📄 main.py
 ┣ 📄 requirements.txt
 ┗ 📄 README.md
```

## Setup Instructions(Implementation Part)

### 1️ Install Dependencies
Run the following command to install the required libraries:
```sh
pip install opencv-python numpy face-recognition dlib mysql-connector-python pygame
```

### 2️ Setup MySQL Database
1. Create a new database:
```sql
CREATE DATABASE face_recognition; 
```
2. Create the table:
```sql
CREATE TABLE selfies (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    gender VARCHAR(10),
    image LONGBLOB,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 3️ Configure Email Credentials
- Replace `sender_email`, `sender_password`, and `receiver_email` in `send_email_notification()` with actual values.
- Enable **Less Secure Apps** or use **App Passwords** in Gmail.

### 4 Run the Application
```sh
python main.py
```

## Usage
- Start the script.
- The camera detects faces and predicts gender.
- If a known face is detected, a selfie is captured and stored in the database.
- An email notification is sent with the captured selfie attached.



