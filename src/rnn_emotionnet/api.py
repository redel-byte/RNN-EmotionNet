from keras.models import load_model
import numpy as np
from functools import cache
from .config import MODEL_PATH
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .preprocessing import encode_text, vocabulary
from .config import ARTIFACT_FIG_PATH, MAX_LEN, EMOTION
from keras.utils import pad_sequences
from joblib import load

vocab = load(ARTIFACT_FIG_PATH.parent / "vocab.joblib")

@cache
def get_model():
    print("Loading model once...")
    return load_model(MODEL_PATH / "lstm.keras")

class PredictRequest(BaseModel):
    text: str = Field(min_length=1)
    top_k: int = Field(default=1, ge=1, le=len(EMOTION))

class TopPrediction(BaseModel):
    label: str
    confidence: float

class PredictResponse(BaseModel):
    text: str
    label: str
    confidence: float
    top_predictions: list[TopPrediction]


app = FastAPI(title="EmotionNet API")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    token_ids = encode_text(text=payload.text, vocab=vocab)

    padded_sequence = pad_sequences(
        [token_ids],
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )

    model = get_model()

    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )

    probabilities = np.asarray(probabilities).reshape(-1)

    top_indices = np.argsort(probabilities)[::-1][:payload.top_k]

    top_predictions = [
        TopPrediction(
            label=EMOTION[index],
            confidence=float(probabilities[index])
        )
        for index in top_indices
    ]

    best_prediction = top_predictions[0]

    return PredictResponse(
        text=payload.text,
        label=best_prediction.label,
        confidence=best_prediction.confidence,
        top_predictions=top_predictions
    )
