"""
Avance 4 - Pipeline de inferencia: deteccion de enemigos en Hollow Knight Silksong.

Carga el modelo YOLO11s entrenado en el Avance 3 (best.pt) con Ultralytics y
dibuja las detecciones (cajas, etiqueta y confianza) usando exclusivamente OpenCV.

Uso:
    python inference.py                      # procesa todo test_media/
    python inference.py --source test_media/video1.mp4 --show
    python inference.py --conf 0.4 --imgsz 640

ANALISIS DE PREDICCIONES SOBRE DATOS NUEVOS (10 capturas 1920x1080, 12 enemigos anotados a mano;
detalle completo en README.md)

Resultados con conf 0.25 e imgsz 960:
    - 4/12 enemigos con caja y clase correctas (precision estricta 40 %, recall estricto 33 %).
    - 5/12 ubicados con la clase incorrecta; 3/12 no detectados; 1 falso positivo de fondo.
    - Ubicacion sin importar la clase: 9/12 (75 %). En el Avance 3 el mAP@50 en test fue 92 %.

Aciertos:
    - Escupebilis pantanoso (211, 0.56), Estacafin (213, 0.58) y Acaro explosivo aislado (209, 211).
    - Casi no hay falsos positivos de fondo: escenarios recargados como la 208 no generan detecciones.

Fallos y limitaciones:
    - Con el umbral optimo del Avance 3 (0.63) no hay ninguna deteccion: la confianza esta
      sobreestimada para datos fuera del dataset (maximo 0.61 en las capturas nuevas).
    - Confusion entre especies parecidas: Suciarachota -> Groal el Grande (214, 215) y
      Acaro explosivo -> Estacafin (210).
    - Clases sin muestras de test en el Avance 3 fallan: Polilla -> Suciacuajo (217),
      Gusasucio no detectado (208).
    - Enemigos camuflados, sumergidos o cortados por el borde no se detectan (208, 212, 216).
    - La clase predicha cambia con imgsz (210: Acaro a 640 px, Estacafin a 960 px), senal de
      un modelo poco robusto.
    - Diferencia de dominio: el entrenamiento usa capturas de video de baja resolucion y sprites
      recortados; las capturas nuevas son nativas y mas nitidas.
"""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Umbral por defecto 0.25 (valor por defecto de Ultralytics). El maximo de la curva F1 del Avance 3
# (conf 0.63) no transfiere a capturas nuevas: con 0.63 no aparece ninguna deteccion (ver README).
DEFAULT_CONF = 0.25
# Resolucion de inferencia: con 960 px los enemigos de capturas 1920x1080 obtienen mas confianza que con 640 px.
DEFAULT_IMGSZ = 960

# Paleta BGR fija, un color por clase (10 clases).
PALETTE = [
    (255, 56, 56), (56, 56, 255), (56, 200, 56), (0, 200, 255), (255, 0, 255),
    (255, 200, 0), (0, 128, 255), (180, 105, 255), (128, 255, 128), (255, 255, 255),
]


def class_color(class_id):
    return PALETTE[class_id % len(PALETTE)]


def draw_detections(frame, result, names):
    """Dibuja cajas, etiqueta y confianza sobre el frame usando solo OpenCV."""
    detections = []
    # Grosor y tamano de texto proporcionales a la resolucion (referencia: 1280 px de ancho).
    k = max(frame.shape[1] / 1280, 0.5)
    line, scale, thickness = max(int(2 * k), 1), 0.6 * k, max(int(1.5 * k), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = names[class_id]
        color = class_color(class_id)
        detections.append((name, conf))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, line)

        label = f"{name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        # Fondo de la etiqueta: arriba de la caja, o adentro si no cabe.
        ty = y1 - 4 if y1 - th - baseline - 4 > 0 else y1 + th + 4
        cv2.rectangle(frame, (x1, ty - th - baseline), (x1 + tw + 4, ty + baseline), color, -1)
        cv2.putText(frame, label, (x1 + 2, ty), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    # Contador de detecciones en la esquina superior izquierda.
    cv2.putText(frame, f"Detecciones: {len(detections)}", (10, int(30 * k)),
                font, 0.8 * k, (0, 255, 255), thickness + 1, cv2.LINE_AA)
    return detections


def read_image(path):
    # imdecode evita fallas de cv2.imread con rutas que tienen tildes en Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image):
    ok, buffer = cv2.imencode(path.suffix or ".jpg", image)
    if ok:
        buffer.tofile(str(path))


def process_image(model, path, out_dir, conf, imgsz, show):
    frame = read_image(path)
    if frame is None:
        print(f"[WARN] No se pudo leer {path.name}")
        return []
    result = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    detections = draw_detections(frame, result, model.names)
    write_image(out_dir / f"{path.stem}_pred.jpg", frame)
    if show:
        cv2.imshow("Inferencia", frame)
        cv2.waitKey(0)
    return detections


def process_video(model, path, out_dir, conf, imgsz, show):
    # Rutas relativas a BASE_DIR: VideoCapture falla con rutas no ASCII en Windows.
    cap = cv2.VideoCapture(os.path.relpath(path, BASE_DIR))
    if not cap.isOpened():
        print(f"[WARN] No se pudo abrir {path.name}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.relpath(out_dir / f"{path.stem}_pred.mp4", BASE_DIR)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    detections, frame_idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        frame_dets = draw_detections(frame, result, model.names)
        detections.extend(frame_dets)
        writer.write(frame)
        # Guarda un frame de muestra cada ~3 segundos para el analisis y el README.
        if frame_idx % int(fps * 3) == 0 and frame_dets:
            write_image(out_dir / f"{path.stem}_frame{frame_idx:05d}.jpg", frame)
        if show:
            cv2.imshow("Inferencia", frame)
            if cv2.waitKey(1) == 27:  # ESC
                break
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"  {frame_idx} frames procesados")
    return detections


def collect_sources(source):
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
    return [source]


def main():
    parser = argparse.ArgumentParser(description="Inferencia YOLO11s - enemigos de Silksong")
    parser.add_argument("--source", default="test_media", help="Imagen, video o carpeta")
    parser.add_argument("--weights", default="best.pt", help="Pesos entrenados en el Avance 3")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Umbral de confianza")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Resolucion de inferencia")
    parser.add_argument("--out", default="outputs", help="Carpeta de salida")
    parser.add_argument("--show", action="store_true", help="Mostrar ventana con OpenCV")
    args = parser.parse_args()

    os.chdir(BASE_DIR)
    weights = BASE_DIR / args.weights
    if not weights.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {weights}")
    model = YOLO(str(weights))
    print("Clases del modelo:", list(model.names.values()))

    out_dir = BASE_DIR / args.out
    out_dir.mkdir(exist_ok=True)

    rows = []
    for path in collect_sources(BASE_DIR / args.source):
        print(f"Procesando {path.name}")
        if path.suffix.lower() in VIDEO_EXT:
            detections = process_video(model, path, out_dir, args.conf, args.imgsz, args.show)
        else:
            detections = process_image(model, path, out_dir, args.conf, args.imgsz, args.show)

        counts = Counter(name for name, _ in detections)
        mean_conf = sum(c for _, c in detections) / len(detections) if detections else 0.0
        print(f"  {len(detections)} detecciones, confianza media {mean_conf:.2f}: {dict(counts)}")
        rows.append({
            "archivo": path.name,
            "detecciones": len(detections),
            "confianza_media": round(mean_conf, 3),
            "clases": "; ".join(f"{k}={v}" for k, v in counts.most_common()),
        })

    cv2.destroyAllWindows()
    with open(out_dir / "resumen_detecciones.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["archivo", "detecciones", "confianza_media", "clases"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Resultados guardados en {out_dir}")


if __name__ == "__main__":
    main()
