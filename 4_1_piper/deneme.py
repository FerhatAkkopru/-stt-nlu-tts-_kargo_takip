import os
import time
import numpy as np
import requests
import json
import subprocess
import nltk
from nltk.tokenize import sent_tokenize
import librosa
import soundfile as sf

# NLTK 'punkt' ilk çalıştırmada gerekir
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("NLTK 'punkt' modeli indiriliyor...")
    nltk.download('punkt')
    print("İndirme tamamlandı.")

# Türkçe için punkt_tab
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("NLTK 'punkt_tab' modeli indiriliyor...")
    nltk.download('punkt_tab')
    print("İndirme tamamlandı.")

# Ayarlar

# Seslendirilecek metin
TEXT_TO_SYNTHESIZE = """
Merhaba, benim adım Piper. Açık kaynaklı bir metin-ses dönüştürme sistemiyim.
Bu teknoloji, sadece kısa bir ses örneği kullanarak bir kişinin sesini taklit etmemi sağlıyor.
Uzun paragrafları bile bu şekilde doğal bir akışla seslendirebilirim.
NLP entegrasyonu sayesinde metin önce cümlelere ayrılıyor.
Bu sayede hem performans ölçümü hem de maliyet analizi yapabiliyoruz.
"""

# Piper model ayarları
MODEL_PATH = "tr_TR-dfki-medium.onnx"
CONFIG_PATH = "tr_TR-dfki-medium.onnx.json"

# Çıktı dosyası
OUTPUT_WAV_PATH = "piper_turkce_ornek.wav"

# Basit maliyet tahmini (opsiyonel)
ENABLE_COST_ESTIMATION = True
HYPOTHETICAL_GPU_HOURLY_COST_USD = 0.526

# Zamanlayıcılar ve metrikler
total_script_start_time = time.time()
generation_times = []  # Her cümlenin üretim süresini (latency) saklayacak liste

# Geçici klasör
TEMP_FOLDER = "temp_audio"
if not os.path.exists(TEMP_FOLDER):
    os.makedirs(TEMP_FOLDER)

def text_to_speech(text, output_file):
    """Metni Piper ile sese çeviririm."""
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
        print(f"Piper komutu başarısız oldu. Hata kodu: {e.returncode}")
        print(f"Stdout: {e.stdout.decode('utf-8')}")
        print(f"Stderr: {e.stderr.decode('utf-8')}")
        return False
    except FileNotFoundError:
        print("'piper' komutu bulunamadı. 'pip install piper-tts' kurmalıyım.")
        return False

# Metni cümlelere ayırıyorum
print("Metni cümlelere ayırıyorum...")
sentences = sent_tokenize(TEXT_TO_SYNTHESIZE, language='turkish')
sentences = [s.strip() for s in sentences if s.strip()]  # Boş cümleleri kaldır
print(f"Toplam {len(sentences)} cümle bulundu.")

# Her cümleyi ayrı seslendirip geçici kaydediyorum
sentence_files = []
for i, sentence in enumerate(sentences):
    print(f"Cümle {i+1}/{len(sentences)} işleniyor: '{sentence}'")
    temp_file_path = os.path.join(TEMP_FOLDER, f"sentence_{i}.wav")
    
    # Latency ölçümü
    synthesis_start_time = time.time()
    
    # Piper ile ses üret
    success = text_to_speech(sentence, temp_file_path)
    
    synthesis_end_time = time.time()
    
    if success:
        latency = synthesis_end_time - synthesis_start_time
        generation_times.append(latency)
        print(f"-> Bitti. Gecikme (Latency): {latency:.2f} saniye")
        sentence_files.append(temp_file_path)
    else:
        print(f"-> Hata: Cümle işlenemedi")

print("\nCümleleri seslendirdim. Şimdi birleştiriyorum...")

# Birleştirme
if not sentence_files:
    print("Seslendirilecek cümle bulunamadı. Program sonlandırılıyor.")
else:
    combined_audio = None
    sample_rate = 22050  # Piper'ın varsayılan sample rate'i
    
    for file in sentence_files:
        if os.path.exists(file):
            audio_data, sr = librosa.load(file, sr=sample_rate)
            if combined_audio is None:
                combined_audio = audio_data
            else:
                combined_audio = np.concatenate([combined_audio, audio_data])

    # Çıktıyı kaydediyorum
    if combined_audio is not None:
        sf.write(OUTPUT_WAV_PATH, combined_audio, sample_rate)
        print(f"Ses başarıyla birleştirildi ve '{OUTPUT_WAV_PATH}' olarak kaydedildi.")
    else:
        print("Hata: Ses birleştirilemedi")

# Temizlik
print("Geçici dosyaları temizliyorum...")
for file in sentence_files:
    if os.path.exists(file):
        os.remove(file)
if os.path.exists(TEMP_FOLDER):
    os.rmdir(TEMP_FOLDER)
print("Temizlik tamamlandı.\n")

# Kısa rapor
total_script_end_time = time.time()
total_script_duration = total_script_end_time - total_script_start_time
total_generation_time = sum(generation_times)
final_audio_duration = len(combined_audio) / sample_rate if 'combined_audio' in locals() and combined_audio is not None else 0

print("--- PERFORMANS VE MALİYET RAPORU ---")
print("-" * 40)

# Latency
if generation_times:
    print("Latency (Sentezleme Gecikmesi) Analizi:")
    print(f"  - Toplam Cümle Sayısı: {len(generation_times)}")
    print(f"  - Toplam Sentezleme Süresi: {total_generation_time:.2f} saniye")
    print(f"  - Ortalama Gecikme (cümle başı): {np.mean(generation_times):.2f} saniye")
    print(f"  - En Düşük Gecikme (en hızlı cümle): {np.min(generation_times):.2f} saniye")
    print(f"  - En Yüksek Gecikme (en yavaş cümle): {np.max(generation_times):.2f} saniye")
    print("-" * 40)

# Genel performans
print("Genel Performans:")
print(f"  - Sonuç Ses Dosyası Uzunluğu: {final_audio_duration:.2f} saniye")

if final_audio_duration > 0:
    rtf = total_generation_time / final_audio_duration
    print(f"  - Real-Time Factor (RTF): {rtf:.3f}")
    if rtf < 1:
        print("    -> (Yorum: Süper! Sistem sesi gerçek zamanlıdan daha hızlı üretiyor.)")
    else:
        print("    -> (Yorum: Sistem sesi gerçek zamanlıdan daha yavaş üretiyor.)")
print("-" * 40)

# Maliyet tahmini
if ENABLE_COST_ESTIMATION:
    estimated_cost = (total_script_duration / 3600) * HYPOTHETICAL_GPU_HOURLY_COST_USD
    
    print("Varsayımsal Bulut Maliyet Tahmini:")
    print(f"  - Toplam Çalışma Süresi: {total_script_duration:.2f} saniye")
    print(f"  - Varsayılan Sunucu Tipi: NVIDIA T4 GPU'lu bir bulut sunucusu")
    print(f"  - Varsayılan Saatlik Ücret: ${HYPOTHETICAL_GPU_HOURLY_COST_USD}")
    print(f"  - BU İŞLEM İÇİN TAHMİNİ MALİYET: ${estimated_cost:.8f}")
    print("\n  **NOT:** Bu maliyet, model yükleme süresini de içerir. Gerçek bir sunucu uygulamasında")
    print("  model bir kez yüklenir ve birden çok istek için kullanılır, bu da istek başına maliyeti düşürür.")
    print("-" * 40)

print("İşlem tamamlandı!")