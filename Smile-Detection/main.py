
# Smile Detection Enhanced Version
# Author: (Your Name)
# Description: Detects smiles in real-time using webcam and Haar cascades.

import cv2
import sys

def main():
    print("\nSmile Detection - Press ESC to exit.\n")

    # Load Haar cascade classifiers for face and smile
    smile_cascade = cv2.CascadeClassifier("haarcascade_smile.xml")
    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    # Check if cascades loaded successfully
    if smile_cascade.empty() or face_cascade.empty():
        print("Error: Could not load Haar cascade XML files.")
        sys.exit(1)

    # Open webcam for video capture
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    while True:
        # Read frame from webcam
        ret, frame = video.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Convert frame to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

            # Define region of interest (ROI) for smile detection within the face
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # Detect smiles within the face ROI
            smiles = smile_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.7, minNeighbors=22, minSize=(25, 25))

            for (sx, sy, sw, sh) in smiles:
                # Draw rectangle around smile
                cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (255, 0, 0), 2)
                # Display 'Smiling' label above the face
                cv2.putText(frame, 'Smiling', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)

        # Show the output frame
        cv2.imshow('Smile Detection (ESC to exit)', frame)

        # Exit if ESC key is pressed
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    # Release resources
    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
