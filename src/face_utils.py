import os
import cv2
import numpy as np
from PIL import Image, ImageOps
from collections import deque
from typing import Dict, Tuple, List
import insightface
from .config import KNOWN_FACES_DIR, SMOOTH_WINDOW, CONFIDENCE_THRESHOLD

def fix_orientation(image_path: str):
    try:
        img = Image.open(image_path)
        img = ImageOps.exif_transpose(img)
        img.save(image_path)
    except Exception as e:
        print(f"⚠️ Orientation fix failed for {image_path}: {e}")

class ArcFaceRecognizer:
    def __init__(self, ctx_id: int = 0):
        self.app = insightface.app.FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=ctx_id)

        self.known_embeddings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.box_history: Dict[str, deque] = {}
        self.label_history: Dict[str, deque] = {}

    def load_known_faces(self, folder: str = KNOWN_FACES_DIR):
        if not os.path.exists(folder):
            print(f"❌ ERROR: Folder '{folder}' not found!")
            return

        print("\n==========================")
        print(f"📥 Loading known faces from: {folder}")
        print("==========================\n")

        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(folder, file)
                fix_orientation(path)
                print(f"➡️ Loading: {file}")

                img = cv2.imread(path)
                if img is None:
                    print(f"⚠️ Cannot read {file}\n")
                    continue

                faces = self.app.get(img)
                if len(faces) == 0:
                    print(f"⚠️ No face found in {file}\n")
                    continue
                if len(faces) > 1:
                    print(f"⚠️ Multiple faces found in {file} → Skipped\n")
                    continue

                emb = faces[0].embedding
                if emb is None or len(emb) == 0:
                    print(f"⚠️ No embedding found in {file}\n")
                    continue

                name = os.path.splitext(file)[0]
                self.known_embeddings.append(emb.astype(np.float32))
                self.known_names.append(name)
                print(f"✅ Face loaded: {name}\n")

        print("🎉 Loaded names:", self.known_names)
        print("\n=====================================\n")

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

    def match_embedding(self, emb: np.ndarray) -> Tuple[str, float]:
        if not self.known_embeddings:
            return "Unknown", 0.0

        sims = [self.cosine_similarity(emb, k) for k in self.known_embeddings]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        threshold = CONFIDENCE_THRESHOLD
        conf = np.clip((best_sim - (threshold - 0.1)) / 0.5, 0.0, 1.0)

        if best_sim >= threshold:
            return self.known_names[best_idx], float(conf)
        else:
            return "Unknown", float(conf)

    def smooth_box(self, identity: str, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        if identity not in self.box_history:
            self.box_history[identity] = deque(maxlen=SMOOTH_WINDOW)
        self.box_history[identity].append(box)
        arr = np.array(self.box_history[identity])
        return tuple(np.mean(arr, axis=0).astype(int))

    def stable_label(self, identity: str) -> str:
        if identity not in self.label_history:
            self.label_history[identity] = deque(maxlen=SMOOTH_WINDOW)
        self.label_history[identity].append(identity)
        names = list(self.label_history[identity])
        return max(set(names), key=names.count)

    def process_frame(self, bgr_frame: np.ndarray, downsample: float = 0.25):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (0, 0), fx=downsample, fy=downsample)

        faces = self.app.get(small)
        results = []

        for f in faces:
            x1, y1, x2, y2 = f.bbox.astype(int)
            x1 = int(x1 / downsample)
            y1 = int(y1 / downsample)
            x2 = int(x2 / downsample)
            y2 = int(y2 / downsample)

            emb = f.embedding.astype(np.float32)
            name, conf = self.match_embedding(emb)

            sm_box = self.smooth_box(name, (y1, x2, y2, x1))
            stable_name = self.stable_label(name)
            accuracy_percent = int(conf * 100)

            results.append({
                "name": stable_name,
                "accuracy_percent": accuracy_percent,
                "box": sm_box,
            })

        return results
