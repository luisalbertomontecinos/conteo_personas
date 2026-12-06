import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASE_PERSONA = 0          # En COCO, la clase 0 es "person"
CONFIANZA_MINIMA = 0.4
SALTO_CUADROS = 3          # En video se analiza 1 de cada 3 cuadros
COLOR = (0, 200, 255)      # Color de las etiquetas (BGR)
FUENTE = cv2.FONT_HERSHEY_SIMPLEX

CARPETA_RESULTADOS = Path("resultados")
CARPETA_RESULTADOS.mkdir(exist_ok=True)

# Dos modelos separados: uno para fotos y otro para videos.
# Cada uno tiene su candado, así una foto no espera a que termine un video.
modelo_foto = YOLO("yolov8n.pt")
modelo_video = YOLO("yolov8n.pt")
candado_foto = threading.Lock()
candado_video = threading.Lock()


def _dibujar_etiqueta(imagen, caja, texto):
    x1, y1, x2, y2 = (int(v) for v in caja)
    cv2.rectangle(imagen, (x1, y1), (x2, y2), COLOR, 2)
    (ancho, alto), base = cv2.getTextSize(texto, FUENTE, 0.6, 2)
    y_fondo = max(0, y1 - alto - base - 6)
    cv2.rectangle(imagen, (x1, y_fondo), (x1 + ancho + 6, y_fondo + alto + base + 6), COLOR, -1)
    cv2.putText(imagen, texto, (x1 + 3, y_fondo + alto + 3), FUENTE, 0.6, (0, 0, 0), 2)


def procesar_foto(bytes_imagen):
    arreglo = np.frombuffer(bytes_imagen, dtype=np.uint8)
    imagen = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)
    if imagen is None:
        raise ValueError("La imagen no es válida")

    with candado_foto:
        resultado = modelo_foto.predict(
            imagen, conf=CONFIANZA_MINIMA, classes=[CLASE_PERSONA], verbose=False
        )[0]

    cajas = resultado.boxes.xyxy.cpu().tolist()
    for i, caja in enumerate(cajas, start=1):
        _dibujar_etiqueta(imagen, caja, f"Persona {i}")

    texto_total = f"Total: {len(cajas)}"
    cv2.putText(imagen, texto_total, (10, 40), FUENTE, 1.2, (0, 0, 0), 5)
    cv2.putText(imagen, texto_total, (10, 40), FUENTE, 1.2, COLOR, 2)

    ok, jpg = cv2.imencode(".jpg", imagen)
    return {"personas": len(cajas), "imagen_anotada": jpg.tobytes()}


def procesar_video(ruta_entrada, id_resultado):
    captura = cv2.VideoCapture(ruta_entrada)
    fps = captura.get(cv2.CAP_PROP_FPS) or 30
    captura.release()

    ruta_salida = CARPETA_RESULTADOS / f"{id_resultado}.mp4"
    ids_unicos = set()
    personas_por_cuadro = []
    escritor = None

    with candado_video:
        resultados = modelo_video.track(
            source=ruta_entrada,
            stream=True,
            persist=False,            # False: cada video empieza en "Persona 1"
            tracker="bytetrack.yaml",
            classes=[CLASE_PERSONA],
            conf=CONFIANZA_MINIMA,
            vid_stride=SALTO_CUADROS,
            verbose=False,
        )
        for r in resultados:
            cuadro = r.orig_img.copy()
            ids = []
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().tolist()
                cajas = r.boxes.xyxy.cpu().tolist()
                for id_persona, caja in zip(ids, cajas):
                    ids_unicos.add(id_persona)
                    _dibujar_etiqueta(cuadro, caja, f"Persona {id_persona}")
            personas_por_cuadro.append(len(ids))

            if escritor is None:
                alto, ancho = cuadro.shape[:2]
                escritor = cv2.VideoWriter(
                    str(ruta_salida),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps / SALTO_CUADROS,
                    (ancho, alto),
                )
            escritor.write(cuadro)

    if escritor is None:
        raise ValueError("No se pudo leer el video")
    escritor.release()

    return {
        "personas_unicas": len(ids_unicos),
        "personas_por_cuadro": personas_por_cuadro,
    }


def limpiar_resultados_viejos(horas=1):
    limite = time.time() - horas * 3600
    for archivo in CARPETA_RESULTADOS.glob("*.mp4"):
        if archivo.stat().st_mtime < limite:
            archivo.unlink(missing_ok=True)