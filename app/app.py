# app_streamlit_base.py
"""
Aplicación Streamlit para consumir la API Flask de YOLO.
"""

import io
from typing import Any, Dict

import requests
import streamlit as st
from PIL import Image

BACKEND_URL = "http://localhost:8000"  # donde corre api_yolo.py


def call_predict_image(
    file,
    conf: float,
    iou: float,
    return_image: bool = True,
) -> Dict[str, Any]:
    """
    Helper para llamar al endpoint /predict-image.
    """
    files = {"file": file}
    data = {
        "conf": str(conf),
        "iou": str(iou),
        "return_image": "true" if return_image else "false",
    }
    resp = requests.post(f"{BACKEND_URL}/predict-image", files=files, data=data)
    resp.raise_for_status()
    return resp.json()


st.set_page_config(
    page_title="YOLO Base Demo",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Demo base YOLO (ejercicio 1)")

st.markdown(
    "Sube una imagen para obtener detecciones usando el modelo entrenado en el backend."
)

st.sidebar.header("Parámetros de inferencia")
conf = st.sidebar.slider("Confianza mínima", 0.0, 1.0, 0.25, 0.01)
iou = st.sidebar.slider("IoU NMS", 0.1, 1.0, 0.45, 0.05)

uploaded_file = st.file_uploader(
    "Sube una imagen",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Imagen cargada", use_column_width=True)

if st.button("🔍 Detectar"):
    if uploaded_file is None:
        st.warning("Primero sube una imagen.")
    else:
        uploaded_file.seek(0)
        with st.spinner("Llamando al backend Flask..."):
            try:
                result = call_predict_image(uploaded_file, conf=conf, iou=iou)
            except Exception as e:
                st.error(f"Error al llamar a la API: {e}")
            else:
                st.success(
                    f"Inferencia completada en {result.get('elapsed_ms', 0)} ms. "
                    f"Detecciones: {len(result['detections'])}."
                )

                col1, col2 = st.columns([2, 1])

                with col1:
                    # Mostrar imagen anotada si viene ruta
                    if "annotated_image" in result:
                        url = BACKEND_URL + result["annotated_image"]
                        resp_img = requests.get(url)
                        img_annotated = Image.open(io.BytesIO(resp_img.content))
                        st.image(
                            img_annotated,
                            caption="Imagen anotada",
                            use_column_width=True,
                        )
                    else:
                        st.info("El backend no devolvió imagen anotada.")

                with col2:
                    st.subheader("Detecciones")
                    st.json(result["detections"])
