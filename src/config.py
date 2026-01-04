import os
from dotenv import load_dotenv

load_dotenv()

# Google Sheets
SHEET_KEY = os.getenv("SHEET_KEY", "YOUR_GOOGLE_SHEET_KEY") 
CREDENTIALS_PATH = os.getenv("CREDENTIALS_PATH", "credentials.json")

# Performance and thresholds
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))  # match threshold on cosine distance proxy
LOG_INTERVAL = int(os.getenv("LOG_INTERVAL", "5"))  # seconds
SMOOTH_WINDOW = int(os.getenv("SMOOTH_WINDOW", "5"))  # frames for smoothing
DOWNSAMPLE = float(os.getenv("DOWNSAMPLE", "0.25"))  # resize factor for processing

# Paths
KNOWN_FACES_DIR = os.getenv("KNOWN_FACES_DIR", "data/known_faces")
LOCAL_LOG_DIR = os.getenv("LOCAL_LOG_DIR", "data/logs")
