"""
Template app.py untuk deploy ke Render.com (free tier) pakai FastAPI.

CARA PAKAI:
1. Push folder ini (app.py, requirements.txt, folder model) ke repo GitHub kamu
2. Di Render.com: New > Web Service > connect ke repo GitHub tersebut
3. Build Command: pip install -r requirements.txt
4. Start Command: uvicorn app:app --host 0.0.0.0 --port $PORT
5. Pilih plan "Free"
6. Setelah deploy selesai, Render kasih URL publik (contoh:
   https://nama-service-kamu.onrender.com), endpoint prediksinya jadi:
   https://nama-service-kamu.onrender.com/predict

CATATAN: di free tier, server "tidur" setelah beberapa menit tanpa traffic.
Request pertama setelah idle akan lambat (cold start), request berikutnya normal.

TODO: SESUAIKAN bagian yang ditandai sesuai struktur model kamu.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# TODO: SESUAIKAN -- ganti dengan path/nama model hasil fine-tuning kamu
MODEL_PATH = "nama-username-kamu/nama-model-kamu"  # atau path folder lokal

LABELS = ["Skizofrenia", "Bipolar", "Depresi"]
THRESHOLD = 0.5

app = FastAPI(title="API Skrining Kesehatan Mental")

# Izinkan request dari Apps Script (server-side, tapi CORS tetap dijaga aman)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: SESUAIKAN -- persempit ke domain Apps Script kamu kalau mau lebih aman
    allow_methods=["*"],
    allow_headers=["*"],
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()


class TextInput(BaseModel):
    text: str


@app.get("/")
def health_check():
    # Endpoint ini berguna buat ngecek server hidup, dan juga dipakai
    # layanan "keep-alive" kalau kamu mau kurangi cold start (opsional)
    return {"status": "ok"}


@app.post("/predict")
def predict(input_data: TextInput):
    text = input_data.text

    if not text or not text.strip():
        return {"error": "Teks tidak boleh kosong"}

    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512, padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).squeeze().tolist()

    if isinstance(probs, float):
        probs = [probs]

    hasil_label = {}
    label_aktif = []
    for label, prob in zip(LABELS, probs):
        hasil_label[label] = round(prob, 4)
        if prob >= THRESHOLD:
            label_aktif.append(label)

    # TODO: SESUAIKAN -- kalau kamu punya head/model terpisah untuk skor
    # urgensi, panggil di sini dan masukkan hasilnya ke response
    urgensi = "Belum diimplementasikan"

    return {
        "label_probabilitas": hasil_label,
        "label_terdeteksi": label_aktif if label_aktif else ["Tidak terdeteksi gejala signifikan"],
        "skor_urgensi": urgensi,
    }
