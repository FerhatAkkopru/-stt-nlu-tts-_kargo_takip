import os
import json
import subprocess
import nltk
from nltk.tokenize import sent_tokenize
import librosa
import soundfile as sf
import numpy as np
import time
import sys

# Ayarlar
JSON_FILE = "../3_answers/answers.json"
OUTPUT_DIR = "static_audio_piper" # Çıktı klasörünü ayırabiliriz
TEMP_FOLDER = "temp_audio_piper"  # Geçici dosyalar

# Piper model ayarları
MODEL_PATH = "tr_TR-dfki-medium.onnx"
CONFIG_PATH = "tr_TR-dfki-medium.onnx.json"

# Model kontrolleri
if not os.path.exists(MODEL_PATH):
    print(f"HATA: Piper modeli '{MODEL_PATH}' bulunamadı.")
    sys.exit(1)
if not os.path.exists(CONFIG_PATH):
    print(f"HATA: Piper config '{CONFIG_PATH}' bulunamadı.")
    sys.exit(1)

# NLTK
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK 'punkt' ve 'punkt_tab' modelleri indiriliyor...")
    nltk.download('punkt')
    nltk.download('punkt_tab')
    print("İndirme tamamlandı.")

# Piper fonksiyonu
def text_to_speech_piper(text, output_file):
    """Piper ile metni sese dönüştür"""
    piper_command = [
        "piper",
        "--model", MODEL_PATH,
        "--config", CONFIG_PATH,
        "--output_file", output_file
    ]
    try:
        process = subprocess.run(
            piper_command,
            input=text.encode('utf-8'),
            capture_output=True,
            check=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"  !! HATA: Piper komutu başarısız oldu: {e.stderr.decode('utf-8')}")
        return False
    except FileNotFoundError:
        print("  !! HATA: 'piper' komutu bulunamadı. 'pip install piper-tts' yaptığınızdan emin olun.")
        sys.exit(1)

# Ana akış
def main():
    # JSON yükle
    try:
        with open(JSON_FILE, "r", encoding="utf-8") as f:
            templates = json.load(f)
    except FileNotFoundError:
        print(f"HATA: '{JSON_FILE}' dosyası bulunamadı.")
        sys.exit(1)

    # 'static_audio_keys' bölümünü al
    static_texts = templates.get("static_audio_keys")
    if not static_texts:
        print(f"HATA: '{JSON_FILE}' içinde 'static_audio_keys' bulunamadı.")
        sys.exit(1)

    # Klasörleri oluştur
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_FOLDER, exist_ok=True)
    
    print(f"Toplam {len(static_texts)} adet statik ses (Piper ile) üretimi başlıyor...")
    
    # Ana döngü
    count_generated = 0
    count_skipped = 0
    total_start_time = time.time()
    
    for key, text_to_synthesize in static_texts.items():
        
        # Çıktı dosyası
        final_output_wav_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        
        # Zaten varsa atla
        if os.path.exists(final_output_wav_path):
            count_skipped += 1
            continue
            
        print(f"\n  Üretiliyor: {key}.wav ('{text_to_synthesize[:40]}...')")
        
        
        # Metni cümlelere ayır
        sentences = sent_tokenize(text_to_synthesize, language='turkish')
        sentences = [s.strip() for s in sentences if s.strip() and s != '.']
        
        if not sentences:
            print("  -> Uyarı: Boş metin, atlanıyor.")
            continue
            
        sentence_files = []
        generation_times = []
        
        # Cümleleri tek tek seslendir
        for i, sentence in enumerate(sentences):
            # Geçici dosya yolu
            temp_file_path = os.path.join(TEMP_FOLDER, f"temp_{key}_{i}.wav")
            
            synthesis_start_time = time.time()
            success = text_to_speech_piper(sentence, temp_file_path)
            synthesis_end_time = time.time()
            
            if success:
                latency = synthesis_end_time - synthesis_start_time
                generation_times.append(latency)
                sentence_files.append(temp_file_path)
            else:
                print(f"  -> Hata: '{sentence}' cümlesi işlenemedi.")
        
        # Birleştir
        if not sentence_files:
            print("  -> Hata: Bu anahtar için hiç ses üretilemedi.")
            continue
            
        combined_audio = None
        # İlk dosyanın örnekleme oranını kullan
        sample_rate = None
        
        audio_segments = []
        for file in sentence_files:
            if os.path.exists(file):
                try:
                    audio_data, sr = librosa.load(file, sr=None) # Orijinal SR'ı al
                    if sample_rate is None:
                        sample_rate = sr # İlk dosyanın SR'ını standart kabul et
                    
                    # Uyuşmazlık olursa yeniden örnekle
                    if sr != sample_rate:
                        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=sample_rate)
                        
                    audio_segments.append(audio_data)
                except Exception as e:
                    print(f"  -> Hata: {file} yüklenemedi: {e}")
        
        if audio_segments:
            combined_audio = np.concatenate(audio_segments)
        
        # Kaydet
        if combined_audio is not None:
            sf.write(final_output_wav_path, combined_audio, sample_rate)
            print(f"  -> Başarılı: '{final_output_wav_path}' oluşturuldu. (Ort. gecikme: {np.mean(generation_times):.2f}s)")
            count_generated += 1
        else:
            print(f"  -> Hata: Ses birleştirilemedi.")
            
        # Geçicileri sil
        for file in sentence_files:
            if os.path.exists(file):
                os.remove(file)
    
    # Temizlik
    if os.path.exists(TEMP_FOLDER) and not os.listdir(TEMP_FOLDER):
        os.rmdir(TEMP_FOLDER)

    total_end_time = time.time()
    print("\n--- İşlem Tamamlandı ---")
    print(f"Toplam Süre: {total_end_time - total_start_time:.2f} saniye")
    print(f"Yeni üretilen dosya sayısı: {count_generated}")
    print(f"Atlanan (zaten varolan) dosya sayısı: {count_skipped}")
    print(f"Tüm statik ses dosyaları (Piper) '{OUTPUT_DIR}' klasöründe hazır.")

if __name__ == "__main__":
    main()