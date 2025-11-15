from flask import Flask, request, jsonify, render_template
import base64
import cv2
import numpy as np
from camera import FaceCamera

app = Flask(
    __name__,
    template_folder='templates'
)

facecam = FaceCamera()

def decode_base64_image(base64_string):
    try:
        header, encoded = base64_string.split(",", 1)
        decoded = base64.b64decode(encoded)
        image = np.frombuffer(decoded, np.uint8)
        return cv2.imdecode(image, cv2.IMREAD_COLOR)
    except Exception as e:
        print("Base64 decode failed:", e)
        return None


@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    data = request.json
    img_b64 = data["image"]

    frame = decode_base64_image(img_b64)

    # Crop + embed (reuse your camera code)
    detected = facecam.get_embedding(frame)

    name, score = facecam.match_face(detected)

    if "Unknown" in name or score < 0.80:
        return jsonify({"success": False, "message": "Face not recognized"})

    # TODO: insert into DB here
    return jsonify({
        "success": True,
        "message": f"Attendance marked for {name}"
    })

@app.route('/attendance')
def attendance_page():
   return render_template("attendance.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5202,     
            ssl_context=("certs/localhost+2.pem", "certs/localhost+2-key.pem")
)
