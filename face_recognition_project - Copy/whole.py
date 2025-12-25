from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import csv
import time
from datetime import datetime

import firebase_admin
from firebase_admin import credentials, firestore

# Initialize Firebase once
if not firebase_admin._apps:
    cred = credentials.Certificate("serviceAccountKey.json")  # your Firebase service key
    firebase_admin.initialize_app(cred)
db = firestore.client()


# Load models
video = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

with open('data/names.pkl', 'rb') as w:
    LABELS = pickle.load(w)
with open('data/faces_data.pkl', 'rb') as f:
    FACES = pickle.load(f)

print('Shape of Faces matrix --> ', FACES.shape)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

imgBackground = cv2.imread("bg2.png")

COL_NAMES = ['NAME', 'TIME']

# Prepare today's attendance file
ts = time.time()
date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
filename = "Attendance/Attendance_" + date + ".csv"
exist = os.path.isfile(filename)

if not exist:
    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(COL_NAMES)

# Dictionary to count in how many rounds each student was detected
round_detections = {}

# Parameters
num_rounds = 3
round_duration = 10          # seconds
interval_between_rounds = 60 # seconds between starts of rounds

print("Starting automated attendance...")

for round_num in range(1, num_rounds + 1):
    print(f"\nRound {round_num} started...")

    detected_in_this_round = set()  # store unique names detected this round
    start_time = time.time()

    while time.time() - start_time < round_duration:
        ret, frame = video.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            crop_img = frame[y:y+h, x:x+w, :]
            resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
            output = knn.predict(resized_img)
            name = str(output[0])

            # Draw rectangle and name
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

            # Add to round detections
            detected_in_this_round.add(name)

        imgBackground[162:162+480, 55:55+640] = frame
        cv2.putText(imgBackground, f"Round {round_num}/{num_rounds}", (830, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("Frame", imgBackground)

        k = cv2.waitKey(1)
        if k == ord('q'):
            video.release()
            cv2.destroyAllWindows()
            exit()

    # Update total detections (count per round)
    for name in detected_in_this_round:
        round_detections[name] = round_detections.get(name, 0) + 1

    print(f"Round {round_num} ended. Waiting for next round...")

    # Countdown timer between rounds
    if round_num < num_rounds:
        wait_time = interval_between_rounds - round_duration
        for remaining in range(wait_time, 0, -1):
            countdown_display = np.zeros((300, 800, 3), dtype=np.uint8)
            msg = f"Next Round Starts in {remaining} sec"
            cv2.putText(countdown_display, msg, (100, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.imshow("Countdown", countdown_display)
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                video.release()
                cv2.destroyAllWindows()
                exit()
        cv2.destroyWindow("Countdown")

print("\nAll rounds completed. Processing final attendance...")

# Students detected in at least 2 rounds
final_present = {name: count for name, count in round_detections.items() if count >= 2}
timestamp = datetime.now().strftime("%H:%M:%S")

if final_present:
    with open(filename, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for name in final_present.keys():
            writer.writerow([name, timestamp])
            db.collection("attendance").document(date).collection("records").add({
                "name": name,
                "time": timestamp
            })
    print("Final attendance stored locally and uploaded to Firebase.")
else:
    print("No student detected in at least 2 rounds. No attendance marked.")
    
# --------- Show Attendance Summary ----------
summary = np.zeros((500, 800, 3), dtype=np.uint8)
cv2.putText(summary, f"Attendance Summary ({date})", (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

y_offset = 120
if final_present:
    for idx, (name, count) in enumerate(final_present.items(), start=1):
        cv2.putText(summary, f"{idx}. {name} - Detected in {count} rounds", (50, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y_offset += 40
else:
    cv2.putText(summary, "No Attendance Marked", (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

cv2.imshow("Attendance Summary", summary)
cv2.waitKey(0)
cv2.destroyAllWindows()
video.release()







# from sklearn.neighbors import KNeighborsClassifier
# import cv2
# import pickle
# import numpy as np
# import os
# import csv
# import time
# from datetime import datetime

# # Load models
# video = cv2.VideoCapture(0)
# facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

# with open('data/names.pkl', 'rb') as w:
#     LABELS = pickle.load(w)
# with open('data/faces_data.pkl', 'rb') as f:
#     FACES = pickle.load(f)

# print('Shape of Faces matrix --> ', FACES.shape)

# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(FACES, LABELS)

# imgBackground = cv2.imread("bg2.png")

# COL_NAMES = ['NAME', 'TIME']

# # Prepare today's attendance file
# ts = time.time()
# date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
# filename = "Attendance/Attendance_" + date + ".csv"
# exist = os.path.isfile(filename)

# if not exist:
#     with open(filename, "w", newline="") as csvfile:
#         writer = csv.writer(csvfile)
#         writer.writerow(COL_NAMES)

# # Keep a counter of detections for each student
# detection_counts = {}

# # Total rounds = 3 (every 1 minute), each round = 10 seconds
# num_rounds = 3
# round_duration = 10  # seconds
# interval_between_rounds = 60  # seconds

# print("Starting automated attendance...")

# for round_num in range(1, num_rounds + 1):
#     print(f"\nRound {round_num} started...")

#     start_time = time.time()
#     while time.time() - start_time < round_duration:
#         ret, frame = video.read()
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         faces = facedetect.detectMultiScale(gray, 1.3, 5)

#         for (x, y, w, h) in faces:
#             crop_img = frame[y:y+h, x:x+w, :]
#             resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
#             output = knn.predict(resized_img)
#             name = str(output[0])

#             # Draw rectangle and name
#             cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
#             cv2.putText(frame, name, (x, y-15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

#             # Increment detection count
#             detection_counts[name] = detection_counts.get(name, 0) + 1

#         imgBackground[162:162+480, 55:55+640] = frame
#         cv2.imshow("Frame", imgBackground)

#         k = cv2.waitKey(1)
#         if k == ord('q'):
#             video.release()
#             cv2.destroyAllWindows()
#             exit()

#     print(f"Round {round_num} ended. Waiting for next round...")
#     if round_num < num_rounds:
#         time.sleep(interval_between_rounds - round_duration)  # wait until next minute

# print("\nAll rounds completed. Processing final attendance...")

# # Mark students detected more than 2 times
# final_present = {name: count for name, count in detection_counts.items() if count >= 3}
# timestamp = datetime.now().strftime("%H:%M:%S")

# if final_present:
#     with open(filename, "a", newline="") as csvfile:
#         writer = csv.writer(csvfile)
#         for name in final_present.keys():
#             writer.writerow([name, timestamp])
#     print("Final attendance marked successfully.")
# else:
#     print("No student detected more than 2 times. No attendance marked.")

# # --------- Show Attendance Summary ----------
# summary = np.zeros((500, 800, 3), dtype=np.uint8)
# cv2.putText(summary, f"Attendance Summary ({date})", (50, 50),
#             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# y_offset = 120
# if final_present:
#     for idx, (name, count) in enumerate(final_present.items(), start=1):
#         cv2.putText(summary, f"{idx}. {name} - Detected {count} times", (50, y_offset),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
#         y_offset += 40
# else:
#     cv2.putText(summary, "No Attendance Marked", (50, 150),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# cv2.imshow("Attendance Summary", summary)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# video.release()

# from sklearn.neighbors import KNeighborsClassifier
# import cv2
# import pickle
# import numpy as np
# import os
# import csv
# import time
# from datetime import datetime

# # Load models
# video = cv2.VideoCapture(0)
# facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

# with open('data/names.pkl', 'rb') as w:
#     LABELS = pickle.load(w)
# with open('data/faces_data.pkl', 'rb') as f:
#     FACES = pickle.load(f)

# print('Shape of Faces matrix --> ', FACES.shape)

# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(FACES, LABELS)

# imgBackground = cv2.imread("bg2.png")

# COL_NAMES = ['NAME', 'TIME']

# # Prepare today's attendance file
# ts = time.time()
# date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
# filename = "Attendance/Attendance_" + date + ".csv"
# exist = os.path.isfile(filename)

# if not exist:
#     with open(filename, "w", newline="") as csvfile:
#         writer = csv.writer(csvfile)
#         writer.writerow(COL_NAMES)

# # Keep track of who is already marked
# marked_students = {}

# while True:
#     ret, frame = video.read()
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     faces = facedetect.detectMultiScale(gray, 1.3, 5)

#     for (x, y, w, h) in faces:
#         crop_img = frame[y:y+h, x:x+w, :]
#         resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
#         output = knn.predict(resized_img)
#         name = str(output[0])

#         # Draw rectangle and name
#         cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
#         cv2.putText(frame, name, (x, y-15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

#         # Mark attendance if not already marked
#         if name not in marked_students:
#             ts = time.time()
#             timestamp = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
#             attendance = [name, timestamp]

#             with open(filename, "a", newline="") as csvfile:
#                 writer = csv.writer(csvfile)
#                 writer.writerow(attendance)

#             marked_students[name] = timestamp

#     # Show frame inside background
#     imgBackground[162:162+480, 55:55+640] = frame
#     cv2.imshow("Frame", imgBackground)

#     k = cv2.waitKey(1)
#     if k == ord('q'):
#         break

# video.release()
# cv2.destroyAllWindows()

# # --------- Show Attendance Summary ----------
# summary = np.zeros((500, 800, 3), dtype=np.uint8)
# cv2.putText(summary, f"Attendance Summary ({date})", (50, 50),
#             cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# y_offset = 120
# for idx, (name, time_) in enumerate(marked_students.items(), start=1):
#     cv2.putText(summary, f"{idx}. {name} - {time_}", (50, y_offset),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
#     y_offset += 40

# if not marked_students:
#     cv2.putText(summary, "No Attendance Marked", (50, 150),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# cv2.imshow("Attendance Summary", summary)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
