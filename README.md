# Maternal Health Risk Demo

An educational FastAPI app that predicts a maternal health risk category from six measurements. It is not a medical device and must not be used for clinical decisions.

## Run locally with Docker

Build the image. The model is trained during this step from the included dataset:

```powershell
docker build -t maternal-health-risk .
```

Run the app:

```powershell
docker run --rm -p 8000:8000 -e PORT=8000 maternal-health-risk
```

Open the UI at <http://localhost:8000> or the interactive API docs at <http://localhost:8000/docs>.

The container listens on the `PORT` environment variable provided by the host, defaulting to `8000`.

## Run locally with Python

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Tests

```powershell
python -m pytest -q
```

## Deployment

Live Render URL: not deployed yet.
