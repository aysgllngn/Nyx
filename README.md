
# NYX — Duyguya Duyarlı Sesli & Yazılı Asistan

NYX; kullanıcının sesinden duygu analizi yapabilen, özelleştirilebilir karakter modlarına sahip ve yanıtlarını **backend tarafında `edge-tts` (`tr-TR-EmelNeural`) ile Türkçe kadın sesiyle** seslendiren sohbet asistanıdır.

## Özellikler

- **Sesli Duygu Analizi:** `librosa` ile MFCC özellik çıkarımı ve `emotion_voice_model.keras` modeli üzerinden `notr`, `mutlu`, `uzgun` ve `anksiyete` sınıflandırması.
- **Yazılı ve Sesli Sohbet:** `/chat-text` ve `/chat-voice` FastAPI uç noktaları üzerinden Gemini (`gemini-3.5-flash-lite`) ile doğal Türkçe yanıt üretimi.
- **Özelleştirilebilir Karakter (`PERSONA_MODE`):** `tatli_kanka`, `esprili_kanka`, `sakin_destek` ve `ozel` modlarıyla tonu kolayca değiştirme imkânı.
- **Duyguya Göre Davranış:** Üzgün veya kaygılı duygularda moral yükselten Türkçe şarkı önerisi ve kısa internet/meme esprisi ekleme.
- **Backend Kadın Sesi (`/tts`):** Tarayıcıdaki sistem seslerine bağımlı kalmadan `edge-tts` (`tr-TR-EmelNeural`) ile duyguya göre hız/ton ayarlı MP3 üretimi ve oynatımı.

## Proje Yapısı

```text
Nyx/
├── backend/
│   ├── main.py
│   ├── emotion_voice_model.keras
│   ├── requirements.txt
│   └── .env
└── frontend/
    └── index.html

## Kurulum ve Çalıştırma

Projeyi yerel ortamda çalıştırmak için aşağıdaki adımları sırayla uygulayabilirsin.

### 1. Ortam Değişkenlerini Ayarla
`Nyx/backend` klasöründe `.env` dosyası oluştur (veya mevcut dosyayı aç) ve Gemini API anahtarını ekle:

```env
GEMINI_API_KEY=api_anahtarin_buraya

2. Gerekli Kütüphaneleri Kur
Terminali Nyx/backend dizininde aç ve temel paketlerle birlikte edge-tts kütüphanesini yükle:

PowerShell
cd Nyx\backend
python -m pip install -r requirements.txt
python -m pip install -U edge-tts
Not: emotion_voice_model.keras dosyasının Nyx/backend/emotion_voice_model.keras yolunda bulunduğundan emin ol.

3. Backend Sunucusunu Başlat
Aynı terminalde (Nyx/backend) FastAPI sunucusunu başlat:

PowerShell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
8000 portu başka bir işlem tarafından kullanılıyorsa (Errno 10048), sunucuyu farklı bir portta açabilirsin:

PowerShell
python -m uvicorn main:app --host 127.0.0.1 --port 8001

4. Arayüzü Aç ve Bağlantıyı Kontrol Et
Nyx/frontend/index.html dosyasını tarayıcıda aç (veya VS Code üzerinden Live Server ile çalıştır).

Backend'i 8001 portunda başlattıysan sayfanın sol üstündeki Ayar menüsünden Backend Adresi alanını http://127.0.0.1:8001 olarak güncelle.

Durum göstergesinin Bağlı göründüğünü kontrol ettikten sonra mesaj yazarak veya Konuş butonuyla sesli olarak NYX ile sohbete başlayabilirsin.

##Ya da aşağıdaki canlı linkten direkt olarak siteye erişebilirsin!!!
https://listenernyx.netlify.app/
