from fastapi import FastAPI, File, HTTPException, UploadFile
import cv2
import numpy as np
from detector import contar_personas

app = FastAPI(title="API de conteo de personas")


@app.get("/")
def inicio():
    return {"estado": "activo"}


@app.post("/contar")
async def contar(imagen: UploadFile = File(...)):
    contenido = await imagen.read()
    arreglo = np.frombuffer(contenido, dtype=np.uint8)
    foto = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)

    if foto is None:
        raise HTTPException(status_code=400, detail="La imagen no es válida")

    total, cajas = contar_personas(foto)
    return {"personas": total, "detecciones": cajas}