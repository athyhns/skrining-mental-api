"""
Backend FastAPI Skrining Kesehatan Mental
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

HF_REPO = "athyhns/skrining-mental-models"

LABELS = ["Skizofrenia", "Gangguan Bipolar", "Depresi"]
THRESHOLD = 0.5

app = FastAPI(title="API Skrining Kesehatan Mental")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model Penyakit
print("Memuat Model Penyakit dari Hugging Face...")
tokenizer_penyakit = AutoTokenizer.from_pretrained(HF_REPO, subfolder="indobert_mental_health_final")
model_penyakit = AutoModelForSequenceClassification.from_pretrained(HF_REPO, subfolder="indobert_mental_health_final")
model_penyakit.eval()

# Load Model Urgensi
print("Memuat Model Urgensi dari Hugging Face...")
# Tokenizer bisa pakai yang penyakit karena sama-sama berbasis IndoBERT
model_urgensi = AutoModelForSequenceClassification.from_pretrained(HF_REPO, subfolder="indobert_urgensi_final")
model_urgensi.eval()

class TextInput(BaseModel):
    text: str

@app.get("/")
def health_check():
    return {"status": "ok", "message": "API Skrining Kesehatan Mental Aktif dan siap menerima traffic!"}

@app.post("/predict")
def predict(input_data: TextInput):
    text = input_data.text

    if not text or not text.strip():
        return {"error": "Teks tidak boleh kosong"}

    # 1. Prediksi Penyakit
    inputs = tokenizer_penyakit(
        text, return_tensors="pt", truncation=True, max_length=512, padding=True
    )

    with torch.no_grad():
        out_penyakit = model_penyakit(**inputs)
        probs_p = torch.sigmoid(out_penyakit.logits).squeeze().tolist()

    if isinstance(probs_p, float):
        probs_p = [probs_p]

    hasil_label = {}
    label_aktif = []
    for label, prob in zip(LABELS, probs_p):
        hasil_label[label] = round(prob, 4)
        if prob >= THRESHOLD:
            label_aktif.append(label)

    # 2. Prediksi Urgensi
    with torch.no_grad():
        out_urgensi = model_urgensi(**inputs)
        logits_u = out_urgensi.logits
        
    pred_urgensi_idx = np.argmax(logits_u.numpy()[0])
    urgensi_asli = int(pred_urgensi_idx) + 1 
    
    if urgensi_asli == 3:
        urgensi_teks = "TINGGI (Ada Indikasi Krisis / Ancaman)"
    elif urgensi_asli == 2:
        urgensi_teks = "SEDANG (Gangguan Emosional Cukup Mengganggu)"
    else:
        urgensi_teks = "RENDAH (Curhatan Biasa / Informasional)"

    return {
        "label_probabilitas": hasil_label,
        "label_terdeteksi": label_aktif if label_aktif else ["Tidak terdeteksi gejala signifikan"],
        "skor_urgensi": urgensi_teks,
        "urgensi_level": urgensi_asli
    }
