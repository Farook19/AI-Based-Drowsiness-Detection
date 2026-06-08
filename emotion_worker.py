import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import cv2
from deepface import DeepFace

img_path = sys.argv[1]
img = cv2.imread(img_path)
if img is None:
    print(json.dumps({"emotion": "Neutral"}))
    sys.exit(0)

try:
    result = DeepFace.analyze(img, actions=["emotion"], enforce_detection=False, silent=True)
    emotion = result[0]["dominant_emotion"].capitalize()
    print(json.dumps({"emotion": emotion}))
except Exception:
    print(json.dumps({"emotion": "Neutral"}))
