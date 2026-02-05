from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://vision-ui.onrender.com"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carga del modelo YOLO
model = YOLO("model/best.pt")

# Mapeo de nombres de clase
LABEL_MAP = {
    "dog": "Perro",
    "cat": "Gato"
}

@app.post("/detect")
async def detect(image: UploadFile = File(...)):
    try:
        # Leer imagen
        contents = await image.read()
        np_img = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "No se pudo decodificar la imagen."}

        # Detección con YOLO
        results = model(img)[0]

        counts = {v: 0 for v in LABEL_MAP.values()}
        detections = []

        h, w = img.shape[:2]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            raw_name = model.names[cls_id]

            if raw_name not in LABEL_MAP:
                continue  # Ignorar clases que no sean dog/cat

            name = LABEL_MAP[raw_name]
            x1, y1, x2, y2 = [round(coord, 2) for coord in box.xyxy[0].tolist()]

            # Guardar detección
            detections.append({
                "class": name,
                "confidence": round(conf, 2),
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
            })

            # Incrementar contador
            counts[name] += 1

        return {
            "counts": counts,
            "detections": detections
        }

    except Exception as e:
        return {"error": f"Ocurrió un error durante la detección: {str(e)}"}