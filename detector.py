from ultralytics import YOLO

# Se descarga automáticamente la primera vez (yolov8n es el modelo más liviano)
modelo = YOLO("yolov8n.pt")

CLASE_PERSONA = 0       # En COCO, la clase 0 es "person"
CONFIANZA_MINIMA = 0.4  # Más alto = menos falsos positivos, pero puede omitir personas


def contar_personas(imagen):
    resultado = modelo.predict(
        imagen,
        conf=CONFIANZA_MINIMA,
        classes=[CLASE_PERSONA],
        verbose=False,
    )[0]

    cajas = []
    if resultado.boxes is not None:
        for caja, confianza in zip(resultado.boxes.xyxy.cpu().tolist(),
                                   resultado.boxes.conf.cpu().tolist()):
            cajas.append({
                "caja": [round(v, 1) for v in caja],
                "confianza": round(confianza, 3),
            })

    return len(cajas), cajas