from flask import Flask, render_template, Response, request, redirect, url_for, jsonify
import cv2
import mediapipe as mp
import numpy as np
import time
import os
import webbrowser
import pyttsx3
import pygame
from gtts import gTTS
from threading import Timer, Thread
import tempfile
import subprocess
import json as _json

app = Flask(__name__)

# ---------------- DeepFace subprocess path ----------------
DF_PYTHON = os.path.join(os.path.dirname(__file__), ".venv_df", "Scripts", "python.exe")
DF_WORKER = os.path.join(os.path.dirname(__file__), "emotion_worker.py")
DF_FRAME  = os.path.join(os.path.dirname(__file__), "static", "_df_frame.jpg")

def analyze_emotion_async(frame):
    """Save frame and call DeepFace worker in background thread."""
    def _run():
        try:
            cv2.imwrite(DF_FRAME, frame)
            out = subprocess.check_output(
                [DF_PYTHON, DF_WORKER, DF_FRAME],
                timeout=5, stderr=subprocess.DEVNULL
            )
            data = _json.loads(out.decode("utf-8").strip().splitlines()[-1])
            state["expression"] = data.get("emotion", "Neutral")
        except Exception:
            pass
    Thread(target=_run, daemon=True).start()

# ---------------- Snapshots ----------------
ALERT_FOLDER = os.path.join("static", "alerts")
os.makedirs(ALERT_FOLDER, exist_ok=True)

# ---------------- Voice ----------------
LANG_CODES = {"English": None, "Hindi": "hi", "Telugu": "te", "Kannada": "kn"}

def _speak_worker(text, language):
    try:
        if LANG_CODES.get(language) is None:
            e = pyttsx3.init()
            e.setProperty("rate", 150)
            e.say(text)
            e.runAndWait()
        else:
            tts = gTTS(text=text, lang=LANG_CODES[language])
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
                tmp = f.name
            tts.save(tmp)
            mx = pygame.mixer
            mx.init()
            mx.music.load(tmp)
            mx.music.play()
            while mx.music.get_busy():
                pygame.time.Clock().tick(10)
            mx.music.unload()
            mx.quit()
            os.remove(tmp)
    except Exception as ex:
        print("Voice error:", ex)

def speak(text, language="English"):
    Thread(target=_speak_worker, args=(text, language), daemon=True).start()

# ---------------- Messages ----------------
messages = {
    "English": "You look sleepy. Please take rest for a few minutes.",
    "Hindi": "आपको नींद आ रही है। कृपया कुछ मिनट आराम करें।",
    "Telugu": "మీకు నిద్ర వస్తోంది. దయచేసి కొన్ని నిమిషాలు విశ్రాంతి తీసుకోండి.",
    "Kannada": "ನೀವు ನಿದ್ರಾವಸ್ಥೆಯಲ್ಲಿ ಇದ್ದೀರಿ. ದಯವಿಟ್ಟು ಕೆಲವು ನಿಮಿಷ ವಿಶ್ರಾಂತಿ ತೆಗೆದುಕೊಳ್ಳಿ."
}

selected_language = "English"

# ---------------- MediaPipe ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1, refine_landmarks=False,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
KEY_DOTS  = [*LEFT_EYE, *RIGHT_EYE, 61, 291, 13, 14, 70, 300, 1, 4, 5]

# Mouth landmarks for yawn
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291

# Head pose landmarks
NOSE_TIP   = 1
CHIN       = 152
L_EYE_CORNER = 33
R_EYE_CORNER = 263
L_MOUTH    = 61
R_MOUTH    = 291

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0

def mouth_aspect_ratio(pts):
    mh = np.linalg.norm(pts[MOUTH_BOTTOM] - pts[MOUTH_TOP])
    mw = np.linalg.norm(pts[MOUTH_RIGHT]  - pts[MOUTH_LEFT])
    return mh / (mw + 1e-6)

def get_head_pose(pts, w, h):
    """Returns (yaw, pitch) in degrees using 2D landmark geometry."""
    # Horizontal symmetry → yaw
    eye_mid_x   = (pts[L_EYE_CORNER][0] + pts[R_EYE_CORNER][0]) / 2
    mouth_mid_x = (pts[L_MOUTH][0]      + pts[R_MOUTH][0])      / 2
    nose_x      = pts[NOSE_TIP][0]
    yaw = (nose_x - (eye_mid_x + mouth_mid_x) / 2) / (w / 2) * 90

    # Vertical: nose vs chin vs eye midpoint → pitch
    eye_mid_y  = (pts[L_EYE_CORNER][1] + pts[R_EYE_CORNER][1]) / 2
    chin_y     = pts[CHIN][1]
    nose_y     = pts[NOSE_TIP][1]
    face_h     = chin_y - eye_mid_y + 1e-6
    pitch = ((nose_y - eye_mid_y) / face_h - 0.5) * 90
    return round(float(yaw), 1), round(float(pitch), 1)

# ---------------- State ----------------
session_start = time.time()
state = {
    "status": "Starting...", "language": selected_language,
    "alerts": 0, "last_snapshot": "", "ear": 0.0,
    "expression": "Neutral", "alert_log": [],
    "eyes_closed_start": None, "last_alert_time": 0,
    "yawning": False, "yawn_count": 0,
    "head_yaw": 0.0, "head_pitch": 0.0,
    "drowsiness_score": 0, "ear_history": []
}

cap = cv2.VideoCapture(0)

# ---------------- Frame Generator ----------------
def generate_frames():
    global selected_language
    EAR_THRESHOLD  = 0.18
    MAR_THRESHOLD  = 0.55   # yawn threshold
    YAW_THRESHOLD  = 25     # degrees left/right
    PITCH_THRESHOLD= 20     # degrees down (nodding)
    DROWSY_SECONDS = 2.0
    ALERT_COOLDOWN = 3.0
    frame_count    = 0
    yawn_open      = False

    while True:
        success, frame = cap.read()
        if not success:
            state["status"] = "Camera Error"
            time.sleep(0.1)
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_count += 1

        if results.multi_face_landmarks:
            pts = np.array([[int(lm.x * w), int(lm.y * h)]
                            for lm in results.multi_face_landmarks[0].landmark])

            # ── EAR ──
            ear = (eye_aspect_ratio(pts[LEFT_EYE]) + eye_aspect_ratio(pts[RIGHT_EYE])) / 2.0
            state["ear"] = round(ear, 3)

            # ── EAR history for drowsiness score (last 90 frames ~3s) ──
            history = state["ear_history"]
            history.append(ear)
            if len(history) > 90:
                history.pop(0)
            low_frames = sum(1 for e in history if e < EAR_THRESHOLD)
            state["drowsiness_score"] = min(100, int(low_frames / 90 * 100 * 3))

            # ── Yawn (MAR) ──
            mar = mouth_aspect_ratio(pts)
            if mar > MAR_THRESHOLD:
                if not yawn_open:
                    yawn_open = True
                state["yawning"] = True
            else:
                if yawn_open:
                    state["yawn_count"] += 1
                    yawn_open = False
                state["yawning"] = False

            # ── Head pose ──
            yaw, pitch = get_head_pose(pts, w, h)
            state["head_yaw"]   = yaw
            state["head_pitch"] = pitch
            distracted = abs(yaw) > YAW_THRESHOLD or pitch > PITCH_THRESHOLD

            # ── DeepFace every 10 frames ──
            if frame_count % 10 == 0:
                analyze_emotion_async(frame.copy())

            # ── Bounding box ──
            x1 = max(0, int(pts[:, 0].min()) - 10)
            y1 = max(0, int(pts[:, 1].min()) - 10)
            x2 = min(w, int(pts[:, 0].max()) + 10)
            y2 = min(h, int(pts[:, 1].max()) + 10)

            # ── Landmark dots ──
            for idx in KEY_DOTS:
                cv2.circle(frame, tuple(pts[idx]), 2, (0, 255, 255), -1)

            now = time.time()

            # ── Drowsiness detection ──
            if ear < EAR_THRESHOLD:
                if state["eyes_closed_start"] is None:
                    state["eyes_closed_start"] = now
                duration = now - state["eyes_closed_start"]

                if duration >= DROWSY_SECONDS:
                    state["status"] = "Sleepy"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, "DROWSINESS ALERT!", (40, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    if now - state["last_alert_time"] > ALERT_COOLDOWN:
                        speak(messages[selected_language], selected_language)
                        fname = f"driver_alert_{int(now)}.jpg"
                        cv2.imwrite(os.path.join(ALERT_FOLDER, fname), frame)
                        state["alerts"] += 1
                        state["last_snapshot"] = fname
                        state["last_alert_time"] = now
                        state["alert_log"] = ([time.strftime("%H:%M:%S")] + state["alert_log"])[:5]
                else:
                    state["status"] = "Eyes Closed"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 215, 255), 2)
                    cv2.putText(frame, "Eyes Closed", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
            elif distracted:
                state["eyes_closed_start"] = None
                state["status"] = "Distracted"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
                cv2.putText(frame, "LOOK AT ROAD!", (40, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 3)
            elif state["yawning"]:
                state["eyes_closed_start"] = None
                state["status"] = "Yawning"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, "Yawning Detected", (40, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 3)
            else:
                state["eyes_closed_start"] = None
                state["status"] = "Awake"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, state["expression"], (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, "Driver Awake", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

            # ── Head pose overlay ──
            cv2.putText(frame, f"Yaw:{yaw:+.0f} Pitch:{pitch:+.0f}",
                        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        else:
            state["eyes_closed_start"] = None
            state["ear"] = 0.0
            state["yawning"] = False
            state["expression"] = "Neutral"
            state["status"] = "No Face Detected"
            state["drowsiness_score"] = 0
            cv2.putText(frame, "No Face Detected", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        state["language"] = selected_language
        ret, buf = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

# ---------------- Routes ----------------
@app.route("/")
def index():
    return render_template("index.html", languages=list(messages.keys()),
                           selected_language=selected_language)

@app.route("/status")
def status():
    elapsed = int(time.time() - session_start)
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    return jsonify({**state, "drive_time": f"{h:02}:{m:02}:{s:02}",
                    "eyes_closed_start": None, "last_alert_time": None, "ear_history": None})

@app.route("/set_language", methods=["POST"])
def set_language():
    global selected_language
    lang = request.form.get("language")
    if lang in messages:
        selected_language = lang
        state["language"] = lang
    return redirect(url_for("index"))

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/restart", methods=["POST"])
def restart():
    global session_start
    session_start = time.time()
    state.update({"alerts": 0, "last_snapshot": "", "alert_log": [],
                  "ear": 0.0, "expression": "Neutral", "status": "Starting...",
                  "eyes_closed_start": None, "last_alert_time": 0,
                  "yawning": False, "yawn_count": 0,
                  "head_yaw": 0.0, "head_pitch": 0.0,
                  "drowsiness_score": 0, "ear_history": []})
    return jsonify({"ok": True})

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")

if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(debug=True, use_reloader=False)
