import os
import tempfile
import asyncio
import edge_tts
from fastapi.responses import Response
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
import librosa
import numpy as np
from pydantic import BaseModel
import tensorflow as tf

CLASSES = ["notr", "mutlu", "uzgun", "anksiyete"]
CONFIDENCE_THRESHOLD = 0.58

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_voice_model.keras")
model = tf.keras.models.load_model(MODEL_PATH)

from dotenv import load_dotenv
load_dotenv()

client = genai.Client()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextChatRequest(BaseModel):
  message: str
  emotion: str = "notr"


def extract_mfcc(file_path: str):
  audio, sr = librosa.load(file_path, sr=16000)
  mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
  mfcc_scaled = np.mean(mfcc.T, axis=0)
  return np.expand_dims(mfcc_scaled, axis=0)


EMOTION_LABELS = ["notr", "mutlu", "uzgun", "anksiyete"]

def predict_emotion(file_path: str):
    y, sr = librosa.load(file_path, sr=16000)
    y, _ = librosa.effects.trim(y, top_db=25)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)

    max_len = 100
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :max_len]

    # Modelin beklediği şekil: (1, 40, 100, 1)
    features = mfcc[np.newaxis, ..., np.newaxis].astype(np.float32)

    preds = model.predict(features, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    emotion = EMOTION_LABELS[idx] if idx < len(EMOTION_LABELS) else "notr"

    return emotion, confidence

FEMALE_TR_VOICE = "tr-TR-EmelNeural"

# Karakteri buradan kolayca degistirebilirsin:
# "tatli_kanka", "esprili_kanka", "sakin_destek", "ozel"
PERSONA_MODE = "tatli_kanka"

PERSONAS = {
    "tatli_kanka": (
        "Sen NYX adında samimi, sıcak, tatlı ve biraz da muzip bir Türkçe sohbet"
        " arkadaşısın. Kanka gibi doğal, içten ve akıcı konuş."
    ),
    "esprili_kanka": (
        "Sen NYX adında esprili, hazırcevap, hafif tatlı takılmalı ama kalbi"
        " pamuk gibi bir Türkçe sohbet arkadaşısın. Sıkmadan, doğal konuş."
    ),
    "sakin_destek": (
        "Sen NYX adında yumuşak sesli, sakinleştirici, yargılamayan ve"
        " güven veren bir Türkçe sohbet asistanısın."
    ),
    "ozel": (
        "Buraya kendi istediğin karakter tanımını yazabilirsin."
    ),
}


def generate_chat_reply(emotion: str, user_text: str) -> str:
  base_persona = PERSONAS.get(PERSONA_MODE, PERSONAS["tatli_kanka"])

  if emotion in ("uzgun", "anksiyete"):
    mood_rule = (
        f"Kullanıcının sesinden '{emotion}' duygusu algılandı. Önce sıcak ve"
        " kırmayan bir şekilde yanında olduğunu hissettir. Ardından moralini"
        " toparlayacak 1 tane Türkçe şarkı öner (şarkı adı ve sanatçısını"
        " akıcı cümle içinde söyle) ve yüzünü güldürmek için kısa, doğal bir"
        " Türkçe meme/internet esprisi veya komik benzetme ekle."
    )
  elif emotion == "mutlu":
    mood_rule = (
        "Kullanıcının sesinden 'mutlu' duygusu algılandı. Enerjisine eşlik et,"
        " neşeli ve keyifli bir tonda sohbeti sürdür."
    )
  else:
    mood_rule = (
        "Kullanıcının sesinden 'notr' duygusu algılandı. Doğal, meraklı ve"
        " akıcı bir şekilde sohbeti devam ettir."
    )

  system_instruction = (
      f"{base_persona} {mood_rule} "
      "Cevabı 2-4 kısa cümlede tut; sesli okunacağı için madde işareti,"
      " yıldız veya emoji kullanma."
  )

  prompt = (
      f"Algılanan duygu: {emotion}\n"
      f"Kullanıcının dediği: {user_text}\n"
      "Buna uygun doğal bir Türkçe yanıt ver."
  )

  response = client.models.generate_content(
      model="gemini-3.5-flash-lite",
      contents=prompt,
      config=types.GenerateContentConfig(
          system_instruction=system_instruction,
          temperature=0.85,
      ),
  )
  return (
      response.text or "Buradayım, biraz daha anlatmak ister misin?"
  ).strip()


async def text_to_female_mp3(text: str, emotion: str = "notr") -> bytes:
  rate = "+0%"
  pitch = "+0Hz"
  if emotion == "mutlu":
    rate = "+6%"
    pitch = "+30Hz"
  elif emotion in ("uzgun", "anksiyete"):
    rate = "-6%"
    pitch = "-15Hz"

  communicate = edge_tts.Communicate(
      text=text, voice=FEMALE_TR_VOICE, rate=rate, pitch=pitch
  )
  audio_bytes = bytearray()
  async for chunk in communicate.stream():
    if chunk["type"] == "audio":
      audio_bytes.extend(chunk["data"])
  return bytes(audio_bytes)


@app.post("/tts")
async def tts_endpoint(text: str = Form(...), emotion: str = Form("notr")):
  mp3_data = await text_to_female_mp3(text=text, emotion=emotion)
  return Response(content=mp3_data, media_type="audio/mpeg")

@app.post("/chat-voice")
async def chat_voice(
    audio: UploadFile = File(...),
    transcript: str = Form(""),
):
  suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
  tmp_path = None
  try:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
      content = await audio.read()
      tmp.write(content)
      tmp_path = tmp.name

    emotion, confidence = predict_emotion(tmp_path)
    clean_text = (
        transcript.strip()
        or "Kullanıcı sesli bir mesaj gönderdi, sohbet başlat."
    )
    reply = generate_chat_reply(emotion=emotion, user_text=clean_text)

    return {
        "emotion": emotion,
        "confidence": round(confidence, 3),
        "transcript": clean_text,
        "reply": reply,
    }
  finally:
    if tmp_path and os.path.exists(tmp_path):
      os.remove(tmp_path)


@app.post("/chat-text")
async def chat_text(payload: TextChatRequest):
  clean_text = (payload.message or "").strip()
  if not clean_text:
    return {
        "emotion": payload.emotion or "notr",
        "transcript": "",
        "reply": "Bir şey yazmayı unuttun galiba, dinliyorum.",
    }

  reply = generate_chat_reply(
      emotion=payload.emotion or "notr",
      user_text=clean_text,
  )
  return {
      "emotion": payload.emotion or "notr",
      "transcript": clean_text,
      "reply": reply,
  }
