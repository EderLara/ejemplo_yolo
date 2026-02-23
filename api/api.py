# api_yolo.py
"""
API REST en Flask para servir modelos YOLO entrenados.

- Carga un modelo entrenado desde disco.
- Expone endpoints para inferencia sobre 1 o varias imágenes.
"""

import io
import os
import time
from pathlib import Path
from typing import Dict, Any, List

from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import numpy as np

from ultralytics import YOLO  # motor de modelos YOLO.[web:23][web:49]

# =========================
# Configuración general
# =========================
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Ruta al modelo entrenado (ejercicio base)
MODEL_WEIGHTS = BASE_DIR / "models" / "paneles_best.pt"

# Inicializamos el modelo YOLO una sola vez
model = YOLO(str(MODEL_WEIGHTS))  # carga pesos entrenados.[web:23][web:49]


def yolo_results_to_dict(results) -> Dict[str, Any]:
    """
    Convierte el objeto Results de YOLO en un dict JSON-friendly.

    Parameters:
    - results: lista de Results retornada por model(...).[web:17]

    Return:
    - Diccionario con shape de imagen y lista de detecciones.
    """
    r = results[0]
    boxes = r.boxes  # Boxes object.[web:38]
    H, W = r.orig_shape

    detections: List[Dict[str, Any]] = []

    for box in boxes:
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = model.names.get(cls_id, str(cls_id))

        detections.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf,
                "bbox": xyxy,
            }
        )

    return {
        "image": {
            "width": W,
            "height": H,
        },
        "detections": detections,
    }


@app.route("/health", methods=["GET"])
def health() -> Any:
    """
    Endpoint de salud sencillo para comprobar que la API está viva.

    Return:
    - JSON {"status": "ok"}
    """
    return jsonify({"status": "ok"}), 200


@app.route("/predict-image", methods=["POST"])
def predict_image() -> Any:
    """
    Endpoint para detectar objetos en UNA imagen.

    Request (multipart/form-data):
    - file: archivo de imagen.
    - conf: (opcional) umbral de confianza.
    - iou: (opcional) umbral de IoU.
    - return_image: (opcional) 'true' para devolver imagen anotada.

    Response (JSON):
    - image: width, height.
    - detections: lista de {class_id, class_name, confidence, bbox}.
    - elapsed_ms: tiempo de inferencia.
    - annotated_image: ruta relativa a /outputs (si se pidió).
    """
    if "file" not in request.files:
        return jsonify({"error": "file is required"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    conf = float(request.form.get("conf", 0.25))
    iou = float(request.form.get("iou", 0.45))
    return_image = request.form.get("return_image", "true").lower() == "true"

    img_bytes = file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_np = np.array(image)

    t0 = time.time()
    results = model(
        img_np,
        conf=conf,
        iou=iou,
        verbose=False,
    )
    elapsed_ms = int((time.time() - t0) * 1000)

    payload = yolo_results_to_dict(results)
    payload["elapsed_ms"] = elapsed_ms

    if return_image:
        # r.plot() devuelve la imagen anotada como numpy array.[web:31]
        annotated = results[0].plot()
        filename = f"{int(time.time()*1000)}_{file.filename}"
        save_path = OUTPUT_DIR / filename
        Image.fromarray(annotated).save(save_path)
        payload["annotated_image"] = f"/outputs/{filename}"

    return jsonify(payload), 200


@app.route("/predict-batch", methods=["POST"])
def predict_batch() -> Any:
    """
    Endpoint para procesar VARIAS imágenes en una sola petición.

    Request (multipart/form-data):
    - files: lista de archivos de imagen.
    - conf, iou: igual que /predict-image.

    Response:
    - results: lista de resultados (uno por imagen) con filename y detections.
    - elapsed_ms: tiempo total.
    """
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "files are required"}), 400

    conf = float(request.form.get("conf", 0.25))
    iou = float(request.form.get("iou", 0.45))

    imgs_np: List[np.ndarray] = []
    filenames: List[str] = []

    for f in files:
        if f.filename == "":
            continue
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
        imgs_np.append(np.array(img))
        filenames.append(f.filename)

    if not imgs_np:
        return jsonify({"error": "no valid images"}), 400

    t0 = time.time()
    all_results = model(
        imgs_np,
        conf=conf,
        iou=iou,
        verbose=False,
    )
    elapsed_ms = int((time.time() - t0) * 1000)

    results_payload: List[Dict[str, Any]] = []
    for res, fname in zip(all_results, filenames):
        d = yolo_results_to_dict([res])
        d["filename"] = fname
        results_payload.append(d)

    return jsonify({"results": results_payload, "elapsed_ms": elapsed_ms}), 200


@app.route("/outputs/<path:filename>", methods=["GET"])
def get_output_file(filename: str) -> Any:
    """
    Sirve archivos de la carpeta outputs (imágenes anotadas).
    """
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    # Ejecutar la API:
    #   python api_yolo.py
    app.run(host="0.0.0.0", port=8000, debug=True)
