import os
import platform
import warnings
import cv2
import numpy as np
import mediapipe as mp

# ----------------------------------------------------
#                SUPPRESS LOGS
# ----------------------------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

warnings.filterwarnings("ignore")

from absl import logging
logging.set_verbosity(logging.ERROR)
logging.set_stderrthreshold(logging.ERROR)

# ----------------------------------------------------
#                PLATFORM DETECTION
# ----------------------------------------------------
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
    embedder = FaceNet()  # Pretrained FaceNet
else:
    print("Using TFLite model (fast mode for Raspberry Pi)")
    import tflite_runtime.interpreter as tflite

    interpreter = tflite.Interpreter(model_path="models/facenet.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()


# ----------------------------------------------------
#                NORMALIZATION
# ----------------------------------------------------
def l2_normalize(vec, eps=1e-10):
    norm = np.linalg.norm(vec)
    if norm < eps:
        return vec
    return vec / norm


# ----------------------------------------------------
#                FACE CAMERA CLASS
# ----------------------------------------------------
class FaceCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.known_encodings = []
        self.known_names = []

        print("\nLoading known faces...\n")

        if not os.path.isdir("known"):
            print("[WARNING] No 'known/' directory found.")
            return

        for filename in os.listdir("known"):
            print("Found:", filename)

            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            path = os.path.join("known", filename)
            img = cv2.imread(path)

            if img is None:
                print("[WARNING] Could not read file:", filename)
                continue

            # --- Detect and crop face ---
            face_crop = self.detect_and_crop(img)
            if face_crop is None:
                print("[WARNING] No face detected in:", filename)
                continue

            embedding = self.get_embedding(face_crop)
            if embedding is None:
                print("[WARNING] Embedding failed for:", filename)
                continue

            self.known_encodings.append(embedding)
            self.known_names.append(os.path.splitext(filename)[0])

        print(f"Loaded {len(self.known_encodings)} known faces.\n")

    # ------------------------------------------------
    #              FACE DETECTION + CROPPING
    # ------------------------------------------------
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

            # Expand crop slightly
            expand = 0.05
            x1 = max(0, int(x1 - (x2 - x1) * expand))
            y1 = max(0, int(y1 - (y2 - y1) * expand))
            x2 = min(w, int(x2 + (x2 - x1) * expand))
            y2 = min(h, int(y2 + (y2 - y1) * expand))

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            return crop

    # ------------------------------------------------
    #                GET EMBEDDING
    # ------------------------------------------------
    def get_embedding(self, img):
        if img is None or img.size == 0:
            return None

        # Convert to RGB and resize
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (160, 160)).astype("float32")

        if IS_MAC:
            emb = embedder.embeddings([img_resized])[0]
            return l2_normalize(emb)

        # TFLite
        img_input = img_resized / 255.0
        img_input = np.expand_dims(img_input, axis=0).astype("float32")

        interpreter.set_tensor(input_details[0]["index"], img_input)
        interpreter.invoke()
        emb = interpreter.get_tensor(output_details[0]["index"])[0]

        return l2_normalize(emb)

    # ------------------------------------------------
    #                FACE MATCHING
    # ------------------------------------------------
    def match_face(self, embedding):
        if embedding is None or not self.known_encodings:
            return "Unknown (0.00)", 0.0

        scores = [
            np.dot(embedding, known_emb) /
            (np.linalg.norm(embedding) * np.linalg.norm(known_emb) + 1e-10)
            for known_emb in self.known_encodings
        ]

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        score_text = f"{best_score:.2f}"

        if best_score > 0.80:
            name = self.known_names[best_idx]
            return f"{name} ({score_text})", best_score

        return f"Unknown ({score_text})", best_score

    # ------------------------------------------------
    #                MAIN CAMERA FRAME
    # ------------------------------------------------
    def get_frame(self):
        success, frame = self.video.read()
        if not success:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        faces = []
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

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)

                    area = (x2 - x1) * (y2 - y1)
                    if area < 0.01 * w * h:
                        continue

                    faces.append({"rect": (x1, y1, x2, y2), "area": area})

        if not faces:
            _, jpeg = cv2.imencode(".jpg", frame)
            return jpeg.tobytes()

        # Pick the biggest face
        main_idx = int(np.argmax([f["area"] for f in faces]))
        for idx, face in enumerate(faces):
            x1, y1, x2, y2 = face["rect"]

            if idx == main_idx:
                crop = frame[y1:y2, x1:x2]
                embedding = self.get_embedding(crop)
                name, score = self.match_face(embedding)
                color = (0, 255, 0)
            else:
                name = "Not live"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()
