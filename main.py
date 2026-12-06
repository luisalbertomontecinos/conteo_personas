import base64
import os
import shutil
import tempfile
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from detector import (
    CARPETA_RESULTADOS,
    limpiar_resultados_viejos,
    procesar_foto,
    procesar_video,
)

app = FastAPI(title="API de conteo de personas")


@app.get("/")
def inicio():
    return {"estado": "activo"}


@app.post("/foto")
def contar_foto(imagen: UploadFile = File(...)):
    try:
        resultado = procesar_foto(imagen.file.read())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    return {
        "personas": resultado["personas"],
        "imagen_anotada": base64.b64encode(resultado["imagen_anotada"]).decode("ascii"),
    }


@app.post("/video")
def contar_video(video: UploadFile = File(...)):
    limpiar_resultados_viejos()
    id_resultado = uuid.uuid4().hex

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        shutil.copyfileobj(video.file, tmp)
        ruta_temporal = tmp.name

    try:
        resultado = procesar_video(ruta_temporal, id_resultado)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    finally:
        os.remove(ruta_temporal)

    return {"id": id_resultado, **resultado}


@app.get("/video/{id_resultado}")
def descargar_video(id_resultado: str):
    ruta = CARPETA_RESULTADOS / f"{id_resultado}.mp4"
    if not id_resultado.isalnum() or not ruta.exists():
        raise HTTPException(status_code=404, detail="No encontrado")

    # El video se borra del servidor después de enviarlo al celular
    return FileResponse(
        ruta,
        media_type="video/mp4",
        background=BackgroundTask(ruta.unlink, missing_ok=True),
    )