from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from ultralytics import YOLO

app = FastAPI()
model = YOLO("best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents,np.uint8)
    img = cv2.imdecode(nparr,cv2.IMREAD_COLOR) if contents else None
    if img is None:
        raise HTTPException(status_code=400, detail="That file is not an image I can read.")
    results = model(img)
    detections = []
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            detections.append({'class':model.names[cls],"confidence": conf, "bbox":box.xyxy[0].tolist()})

    return JSONResponse(content={"detections":detections})

