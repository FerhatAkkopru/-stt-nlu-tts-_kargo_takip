## On-Prem Kargo Botu (STT/TTS)

Tamamen lokal çalışan bir kargo destek botu yazdım. NLU’da `multilingual-e5-large`, TTS’de Piper, STT’de `faster-whisper` kullanıyorum. Hedefim internetsiz ortamda doğal bir diyalog deneyimi.

### Kurulum
- Python 3.11 ortamı açıyorum (conda/venv).
- Gerekli paketleri kuruyorum: `pip install -r requirements.txt`
- Piper binary ve Türkçe model dosyalarını `4_1_piper` altına koyuyorum.
- Embedding ve veriler `0_embedding`, `2_user_data`, `3_answers` altında hazır olmalı.

### Çalıştırma
```
cd 5_main_bot
python bot_v2.py
```
İstersen `test` yazarak metin moduna geçebilirsin.

### Kısa hikâye
- PyAudio + speech_recognition macOS ARM’da segfault yaptı.
- STT’yi `sounddevice + faster-whisper (CPU, int8)` ile yeniden yazdım, sorun çözüldü.
- Dinleme süresini 3 saniyeye indirdim; ayarlanabilir.
- `start_listening.wav` opsiyonel.

### Dizinler
- `0_embedding`: Embedding üretimi ve FAISS index.
- `1_similarity`: Konsol üzerinden niyet arama testi.
- `4_1_piper`: Piper ile örnek/durağan ses üretimi.
- `5_main_bot`: Ana bot (STT + NLU + TTS akışı).

### Not
Her şey lokal çalışıyor. Mikrofon iznini macOS’te vermem gerekiyor.


