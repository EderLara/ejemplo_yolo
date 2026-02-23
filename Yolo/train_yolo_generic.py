"""
train_yolo_generic.py

Módulo genérico para entrenar, guardar y probar un modelo YOLO
usando la librería Ultralytics.
"""

from pathlib import Path
from typing import Optional, Union, List

from ultralytics import YOLO  # API moderna YOLO.[web:23][web:49]
# descargar: wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt



def train_yolo_model(
    model_source: str,
    data_yaml: str,
    epochs: int = 50,
    imgsz: int = 640,
    project: str = "runs/train",
    name: str = "exp",
    device: Union[str, int] = "cpu",
) -> YOLO:
    """
    Entrena un modelo YOLO.

    Parámetros:
    - model_source: ruta al modelo base (ej. 'yolov8n.pt') o config (ej. 'yolov8n.yaml').[web:48][web:49]
    - data_yaml: ruta al archivo data.yaml con paths a train/val y clases.[web:48]
    - epochs: número de épocas.
    - imgsz: tamaño de imagen (lado mayor).
    - project: carpeta raíz donde YOLO guardará los runs.
    - name: nombre del experimento dentro del proyecto.
    - device: 'cpu', '0', '0,1', etc.

    Retorna:
    - Objeto YOLO ya entrenado.
    """
    model = YOLO(model_source)  # carga pesos o define arquitectura.[web:23][web:49]

    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        project=project,
        name=name,
        device=device,
    )  # entrena el modelo.[web:48]

    return model


def save_yolo_model(model: YOLO, save_path: str) -> str:
    """
    Guarda el último checkpoint del modelo entrenado.

    YOLO guarda automáticamente 'last.pt' y 'best.pt' en runs/train/...,
    pero aquí mostramos explícitamente cómo copiar/renombrar.

    Parámetros:
    - model: instancia YOLO ya entrenada (con history en model.ckpt o checkpoints).
    - save_path: ruta destino del archivo .pt (ej. 'models/paneles_best.pt').

    Retorna:
    - Ruta final del archivo guardado.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Ultralytics expone model.save() para exportar/checkpoint.[web:23][web:47]
    # Si no quieres exportar a otro formato, puedes simplemente usar:
    model.save(save_path)

    return str(save_path)


def load_yolo_model(weights_path: str) -> YOLO:
    """
    Carga un modelo YOLO desde un archivo de pesos .pt ya entrenado.

    Parámetros:
    - weights_path: ruta al archivo de pesos, ej. 'models/paneles_best.pt'.

    Retorna:
    - Modelo YOLO listo para inferencia.
    """
    return YOLO(weights_path)


def predict_on_image(
    model: YOLO,
    image_path: str,
    conf: float = 0.25,
    iou: float = 0.45,
    save_annotated: bool = True,
    save_dir: Optional[str] = "runs/predict_demo",
) -> List:
    """
    Ejecuta inferencia sobre una imagen.

    Parámetros:
    - model: instancia YOLO ya cargada.
    - image_path: ruta a la imagen.
    - conf: umbral de confianza mínimo.[web:17]
    - iou: umbral IoU para NMS.[web:17]
    - save_annotated: si True, YOLO guarda la imagen anotada en disco.
    - save_dir: carpeta donde guardar los resultados (si save_annotated).

    Retorna:
    - Lista de objetos Results de YOLO para la imagen.[web:17][web:38]
    """
    kwargs = {
        "conf": conf,
        "iou": iou,
        "verbose": False,
    }
    if save_annotated:
        kwargs["save"] = True
        if save_dir is not None:
            kwargs["project"] = save_dir
            kwargs["name"] = "exp"

    results = model(image_path, **kwargs)  # model.predict(...).[web:17][web:23]
    return results


if __name__ == "__main__":
    # Ejemplo de uso rápido (adaptar a tu dataset de paneles):
    base_model = "yolov8n.pt"
    data_yaml = "datasets/paneles/data.yaml"  # ajusta

    model = train_yolo_model(
        model_source=base_model,
        data_yaml=data_yaml,
        epochs=50,
        imgsz=640,
        project="runs/train",
        name="paneles",
        device="0",  # '0' para GPU, 'cpu' para CPU
    )

    saved_model_path = save_yolo_model(model, "models/paneles_best.pt")
    print(f"Modelo guardado en: {saved_model_path}")

    loaded_model = load_yolo_model(saved_model_path)
    test_results = predict_on_image(
        loaded_model,
        image_path="datasets/paneles/test/example.jpg",
        conf=0.3,
        iou=0.45,
        save_annotated=True,
        save_dir="runs/predict_paneles",
    )
    print(test_results[0].boxes)  # info de cajas.[web:38]
