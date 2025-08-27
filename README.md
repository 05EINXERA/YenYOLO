### Japanese Coin Detection (YOLO + FastAPI + Streamlit)

Detect Japanese coins in images using an Ultralytics YOLO model served by FastAPI with a Streamlit UI.

### Prerequisites
- Python 3.9–3.12
- Windows PowerShell (commands below use PowerShell)

### Setup
```powershell
# From the repo root
python -m venv .venv
.\.venv\Scripts\Activate
pip install --upgrade pip
pip install -r requirements.txt
```

Ensure the model file `best.pt` is in the repo root and that `app.py` loads it via `YOLO("best.pt")`.

### Run the API (FastAPI/Uvicorn)
```powershell
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Endpoint:
- POST `http://localhost:8000/predict`
  - Form-data key: `file` (image file: .jpg, .jpeg, .png)

Example request:
```powershell
curl -X POST "http://localhost:8000/predict" `
  -H "Content-Type: multipart/form-data" `
  -F "file=@path\to\image.jpg"
```

### Run the UI (Streamlit)
In a new terminal (keep the API running):
```powershell
streamlit run stream_app.py
```

Open the Streamlit page, upload an image, and it will call the API at `http://localhost:8000/predict`.

### Project Structure
```
app.py            # FastAPI server (loads YOLO model and exposes /predict)
stream_app.py     # Streamlit UI (uploads image and displays detections)
best.pt           # YOLO weights (kept in repo root)
requirements.txt  # Python dependencies
```

### Notes
- The `ultralytics` package will pull the necessary dependencies (e.g., PyTorch). If PyTorch doesn’t install automatically or you need GPU support, install it explicitly from `pytorch.org` with the wheel that matches your CUDA/CPU setup.
- OpenCV wheels (`opencv-python`) are prebuilt and should work on Windows without extra steps.

### Troubleshooting
- If the API reports it cannot find `best.pt`, verify the file exists in the repo root or update the path in `app.py`.
- If `streamlit` shows connection errors, ensure the FastAPI server is running and reachable at `http://localhost:8000`.

