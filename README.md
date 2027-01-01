# YenYOLO

[![check](https://github.com/ch40xx/YenYOLO/actions/workflows/check.yml/badge.svg)](https://github.com/ch40xx/YenYOLO/actions/workflows/check.yml)

Finds Japanese coins in a photo and says which is which: 1, 5, 10, 50, 100 or 500 yen. It is a YOLOv8 model trained on coin photos, served by a small FastAPI API with a Streamlit page on top. The trained model is in the repo, so there is nothing to train or download first.

![The page after uploading a photo of a handful of coins, with a labelled box around each coin it found](examples/app.png)

## Contents

- [How it works](#how-it-works)
- [Try it](#try-it)
- [Use the API](#use-the-api)
- [How well does it work?](#how-well-does-it-work)
- [Troubleshooting](#troubleshooting)
- [For developers](#for-developers)

## How it works

```mermaid
flowchart LR
  P[Photo] --> UI[Streamlit page] --> API[FastAPI /predict] --> M[YOLOv8 model, best.pt]
  M --> D[coin, confidence, box] --> UI
```

1. You upload a photo to the page (or send it straight to the API).
2. The API decodes it and runs the model. A file that isn't an image gets a clear 400 error.
3. Each coin comes back with its value, how sure the model is, and where it is in the photo.
4. The page draws the boxes and lists the details.

## Try it

You need Python 3.10 or newer. It runs without a graphics card.

```sh
git clone https://github.com/ch40xx/YenYOLO.git
cd YenYOLO
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the API:

```sh
uvicorn app:app --port 8000
```

In a second terminal, with the same environment active, start the page:

```sh
streamlit run stream_app.py
```

It opens at http://localhost:8501. Upload [examples/hand.jpg](examples/hand.jpg) to get the picture above.

## Use the API

```sh
curl -F "file=@examples/hand.jpg" http://localhost:8000/predict
```

```json
{"detections": [{"class": "1", "confidence": 0.92, "bbox": [71.4, 428.2, 304.0, 651.2]}]}
```

(One of the coins, rounded.) `bbox` is left, top, right, bottom, in pixels. Interactive docs are at http://localhost:8000/docs.

## How well does it work?

These are the scores saved inside `best.pt` by its own training run (100 epochs at 640 px, August 2025):

| Measure | Validation set |
|---|---|
| Precision | 0.990 |
| Recall | 0.992 |
| mAP50 | 0.995 |
| mAP50-95 | 0.955 |

Validation photos usually look a lot like the training photos, so expect less on your own. On the handful of coins above, a photo from Wikimedia Commons, it finds most of the clear coins and also makes real mistakes:

- **Coins showing the flower side are often misread.** Sizes are hard to judge from one photo, and a 100 yen coin was called 500 with low confidence (0.43).
- **The 5 yen coins are confused with 50 yen.** Both have a hole. One 5 yen coin got both labels.
- **Overlapping coins get missed** or share one box.
- **Old designs aren't covered.** In another test photo, two 100 yen coins from before 1967 were called 1 and 500 yen, with high confidence.

So it works best on current coins, spread out, with the number side up. It doesn't add up a total for you, and it shouldn't be used to count money.

## Troubleshooting

| Problem | Fix |
|---|---|
| The page shows a connection error | Start the API first. The page expects it at `http://localhost:8000`. |
| `best.pt` not found | Run `uvicorn` from the root of the repo. |
| `libGL.so.1` missing on Linux | Install your system's OpenGL library (`libgl1` on Debian and Ubuntu). |
| You want to use an NVIDIA card | Install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) first. |

## For developers

| File | What it is |
|---|---|
| `app.py` | the API |
| `stream_app.py` | the page |
| `best.pt` | the trained model (50 MB) |
| `tests/` | finds the clear coins in the example photo, refuses files that aren't images |

```sh
pip install pytest httpx
python -m pytest
```

The training photos and training script aren't in this repo.

## Credits

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. The example photo is [Japanese coins](https://commons.wikimedia.org/wiki/File:Japanese_coins.jpg) by Mokkie, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0), made smaller, with boxes drawn on it in the screenshot.
