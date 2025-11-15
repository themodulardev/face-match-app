import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import sys
import warnings
warnings.filterwarnings("ignore")
sys.stderr = open(os.devnull, "w")

from absl import logging
logging.set_verbosity(logging.ERROR)
logging.set_stderrthreshold(logging.ERROR)

import cv2
import numpy as np
import mediapipe as mp
import platform
import os

IS_MAC = platform.system() == "Darwin"
IS_PI = platform.machine().startswith("arm") or platform.machine().startswith("aarch")

print("Detected platform:", platform.system(), platform.machine())

mp_face_detection = mp.solutions.face_detection


# ----------------------------------------------------
#                LOAD FACENET MODEL
# ----------------------------------------------------
if IS_MAC:
    print("Using keras_facenet model")
    from keras_facenet import FaceNet
    embedder = FaceNet()

else:
    print("Using TFLite model (fast mode for Raspberry Pi)")
    import tflite_runtime.interpreter as tflite

    interpreter = tflite.Interpreter(model_path="models/facenet.tflite")
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()


# ----------------------------------------------------
#                FACE CAMERA CLASS
# ----------------------------------------------------
class FaceCamera:

    def __init__(self):
        self.video = cv2.VideoCapture(0)

        self.known_encodings = []
        self.known_names = []

        print("Loading known faces...")

        for filename in os.listdir("known"):
            print("Found:", filename)

            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join("known", filename)
                img = cv2.imread(path)

                if img is None:
                    print(f"[WARNING] Could not load {filename}")
                    continue

                # Crop face using mediapipe
                face_crop = self.detect_and_crop(img)
                if face_crop is None:
                    print(f"[WARNING] No face detected in {filename}")
                    continue

                embedding = self.get_embedding(face_crop)
                self.known_encodings.append(embedding)
                self.known_names.append(filename.split(".")[0])

        print("Loaded faces:", self.known_names)


    # ----------------------------------------------------
    #         DETECT + CROP FACE USING MEDIAPIPE
    # ----------------------------------------------------
    def detect_and_crop(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        with mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        ) as detector:
            result = detector.process(rgb)

            if not result.detections:
                return None

            det = result.detections[0]
            bbox = det.location_data.relative_bounding_box

            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            # Expand box by 20%
            expand = 0.2
            x1e = max(0, int(x1 - (x2 - x1) * expand))
            y1e = max(0, int(y1 - (y2 - y1) * expand))
            x2e = min(w, int(x2 + (x2 - x1) * expand))
            y2e = min(h, int(y2 + (y2 - y1) * expand))

            crop = img[y1e:y2e, x1e:x2e]

            if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 40:
                return None

            return crop


    # ----------------------------------------------------
    #              GET FACENET EMBEDDING
    # ----------------------------------------------------
    def get_embedding(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (160, 160)).astype("float32")

        if IS_MAC:
            embedding = embedder.embeddings([img_resized])[0]
        else:
            img_norm = img_resized / 255.0
            img_input = np.expand_dims(img_norm, axis=0).astype("float32")

            interpreter.set_tensor(input_details[0]["index"], img_input)
            interpreter.invoke()
            embedding = interpreter.get_tensor(output_details[0]["index"])[0]

        # Normalize embedding
        embedding = embedding / np.linalg.norm(embedding)
        return embedding


    # ----------------------------------------------------
    #         FACE MATCH – COSINE SIMILARITY
    # ----------------------------------------------------
    def match_face(self, embedding):
        if not self.known_encodings:
            return "Unknown"

        scores = [
            np.dot(embedding, known_emb) /
            (np.linalg.norm(embedding) * np.linalg.norm(known_emb))
            for known_emb in self.known_encodings
        ]

        best_idx = np.argmax(scores)
        best_score = scores[best_idx]

        print("Scores:", scores)
        print("Best score:", best_score)

        # FaceNet threshold (tuned)
        if best_score > 0.65:
            return self.known_names[best_idx]

        return "Unknown"


    # ----------------------------------------------------
    #                  CAMERA FRAME LOOP
    # ----------------------------------------------------
    def get_frame(self):
        success, frame = self.video.read()
        if not success:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        with mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        ) as detector:
            result = detector.process(rgb)

            if result.detections:
                for det in result.detections:
                    bbox = det.location_data.relative_bounding_box

                    x1 = int(bbox.xmin * w)
                    y1 = int(bbox.ymin * h)
                    x2 = int((bbox.xmin + bbox.width) * w)
                    y2 = int((bbox.ymin + bbox.height) * h)

                    # Expand bounding box by 20%
                    expand = 0.2
                    x1e = max(0, int(x1 - (x2 - x1) * expand))
                    y1e = max(0, int(y1 - (y2 - y1) * expand))
                    x2e = min(w, int(x2 + (x2 - x1) * expand))
                    y2e = min(h, int(y2 + (y2 - y1) * expand))

                    face_crop = frame[y1e:y2e, x1e:x2e]

                    if face_crop is None or face_crop.size == 0:
                        continue

                    if face_crop.shape[0] < 40 or face_crop.shape[1] < 40:
                        continue

                    embedding = self.get_embedding(face_crop)
                    name = self.match_face(embedding)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, name,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )

        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()
