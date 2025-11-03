import json
import os
import pickle
import time
import subprocess
import io
import sys
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pydub import AudioSegment
from pydub.playback import play
import threading
import multiprocessing

# STT
SD_SAMPLE_RATE = 16000
try:
    from faster_whisper import WhisperModel
except ImportError:
    print("HATA: 'faster-whisper' kurulmamış görünüyor. 'pip install faster-whisper' ile kurun.")
    sys.exit(1)
try:
    import sounddevice as sd
except ImportError:
    print("HATA: 'sounddevice' kurulmamış görünüyor. 'pip install sounddevice' ile kurun.")
    sys.exit(1)
# ------------------------------


# Gerekli kütüphaneler
try:
    import pydub
    import simpleaudio
except ImportError:
    print("HATA: Gerekli kütüphaneler eksik.")
    print("Lütfen 'pip install pydub simpleaudio' komutunu çalıştırın.")
    sys.exit(1)

# Dosya yolları
FAISS_FILE = "../0_embedding/faiss_index.index"
METADATA_FILE = "../0_embedding/metadata.pkl"
FAKE_DB_FILE = "../2_user_data/user_data.json" 
TEMPLATES_FILE = "../3_answers/answers.json"
STATIC_AUDIO_DIR = "../4_1_piper/static_audio_piper"

# Piper Ayarları
PIPER_MODEL = "../4_1_piper/tr_TR-dfki-medium.onnx"
PIPER_CONFIG = "../4_1_piper/tr_TR-dfki-medium.onnx.json"

# NLU
NLU_MODEL = "intfloat/multilingual-e5-large"

# NLU motoru
class NLUEngine:
    def __init__(self, model_path, faiss_path, meta_path):
        print("[Ana Sistem] NLU Motoru (e5-large) yükleniyor...")
        try:
            self.model = SentenceTransformer(model_path)
            self.index = faiss.read_index(faiss_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
        except Exception as e:
            print(f"HATA: NLU motoru yüklenemedi. Dosya yollarını kontrol edin. Hata: {e}")
            sys.exit(1)
        print("[Ana Sistem] NLU Motoru hazır.")

    def find_intent(self, user_query):
        start_time = time.time()
        query_with_prefix = "query: " + user_query
        query_embedding = self.model.encode([query_with_prefix], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        D, I = self.index.search(query_embedding, k=1)
        result_index = I[0][0]
        matched_data = self.metadata[result_index]
        score = D[0][0]
        intent = matched_data["cevap"]
        latency = time.time() - start_time
        print(f"\n--- NLU Sonucu (Süre: {latency:.2f}s) ---")
        print(f"  > Sorgu: '{user_query}'")
        print(f"  > Bulunan Niyet: {intent} (Skor: {score:.2f})")
        return intent, score

# Ses (TTS + oynatma)
class AudioController:
    def __init__(self, piper_model, piper_config, static_dir):
        self.piper_model = piper_model
        self.piper_config = piper_config
        self.static_dir = static_dir
        print("[Ana Sistem] Ses Kontrolcüsü (Piper) hazır.")

    def get_static_audio(self, key):
        """Statik sesi diskten yükler."""
        file_path = os.path.join(self.static_dir, f"{key}.wav")
        if not os.path.exists(file_path):
            print(f"!! SES HATA: Statik ses dosyası bulunamadı: {file_path}")
            if key == "start_listening": 
                return None
            return None
        try:
            return AudioSegment.from_wav(file_path)
        except Exception as e:
            print(f"HATA: {file_path} yüklenemedi. Hata: {e}")
            return None

    def generate_dynamic_audio(self, text):
        """Metni Piper ile seslendirip döndürür."""
        if not text or not text.strip():
            print("[Ses (Dinamik)] Uyarı: Seslendirilecek metin boş.")
            return None

        print(f"[Ses (Dinamik)] Üretiliyor... (Arka Plan): '{text}'")
        start_time = time.time()
        piper_command = ["piper", "--model", self.piper_model, "--config", self.piper_config, "--output_file", "-"]
        
        try:
            process = subprocess.run(
                piper_command, input=text.encode('utf-8'), capture_output=True, check=True
            )
            wav_data = process.stdout
            if not wav_data:
                print("!! HATA: Piper ses verisi üretmedi (boş çıktı).")
                return None
            
            sound = AudioSegment.from_file(io.BytesIO(wav_data), format="wav")
            latency = time.time() - start_time
            print(f"[Ses (Dinamik)] Üretildi. (Süre: {latency:.2f}s)")
            return sound
        except Exception as e:
            print(f"!! HATA: Dinamik TTS başarısız oldu: {e}")
            return None

    def play_audio_segment(self, audio_segment):
        """AudioSegment'i oynatırım."""
        if audio_segment:
            try:
                play(audio_segment)
            except Exception as e:
                print(f"!! HATA: Ses oynatılamadı: {e}")

# Veri yükleme
def load_json(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"HATA: Kritik dosya bulunamadı: {file_path}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"HATA: JSON dosyası bozuk: {file_path}")
        sys.exit(1)

def get_polite_name(first_name):
    if not first_name: return ""
    if first_name.lower() in ['elif', 'ayşe', 'fatma', 'zeynep', 'emine', 'hatice', 'sibel', 'merve', 'derya', 'leyla', 'selma']:
        return f"{first_name} Hanım"
    else:
        return f"{first_name} Bey"

def get_audio_job(token, customer_data, audio_controller):
    """Token'a göre sesi hazırlar."""
    token_type = token.get("type")
    
    if token_type == "static":
        return audio_controller.get_static_audio(token.get("key"))
        
    elif token_type == "dynamic":
        data_key = token.get("value")
        text_to_say = customer_data.get(data_key)
        
        if data_key == "customer_name_polite":
            text_to_say = get_polite_name(customer_data.get("firstName"))
            
        return audio_controller.generate_dynamic_audio(str(text_to_say))
    return None

# STT
class SpeechTranscriber:
    def __init__(self, model_size="base"):
        print(f"[Ana Sistem] STT Motoru (Whisper {model_size}) yükleniyor...")
        self.model_size = model_size
        try:
            self.whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        except Exception as e:
            print(f"HATA: faster-whisper modeli yüklenemedi. Hata: {e}")
            sys.exit(1)
        print("[Ana Sistem] STT Motoru (Whisper) hazır.")
            
    def listen_and_transcribe(self):
        """Mikrofonu kısa süre dinleyip metne çeviririm."""
        try:
            print("\n[STT] Dinliyorum... (Lütfen konuşun)")
            duration_seconds = 3
            try:
                sd.default.samplerate = SD_SAMPLE_RATE
                sd.default.channels = 1
            except Exception:
                pass
            audio_np = sd.rec(int(duration_seconds * SD_SAMPLE_RATE), samplerate=SD_SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()

            print("[STT] Ses alındı, Whisper ile işleniyor...")
            start_time = time.time()

            segments, info = self.whisper_model.transcribe(audio_np.flatten(), language='tr', vad_filter=True)
            text = " ".join([seg.text for seg in segments]).strip().lower()

            latency = time.time() - start_time
            print(f"[STT] İşleme tamamlandı. (Süre: {latency:.2f}s)")
            return text
        except Exception as e:
            print(f"[STT] Beklenmedik STT Hatası: {e}")
            return ""

# Ana diyalog
def main():
    # Motorları ve verileri yüklerim
    nlu = NLUEngine(NLU_MODEL, FAISS_FILE, METADATA_FILE)
    audio = AudioController(PIPER_MODEL, PIPER_CONFIG, STATIC_AUDIO_DIR)
    stt = SpeechTranscriber(model_size="base")
    db = load_json(FAKE_DB_FILE)
    templates = load_json(TEMPLATES_FILE)
    
    print("\n" + "="*50)
    print("      ON-PREMISE KARGO BOTU (Faz 5.0 - STT Entegreli)      ") # Versiyonu güncelledim
    print("="*50)

    current_customer_id = None

    while True:
        try:
            if not current_customer_id:
                user_input = input(f"\n(Sistem) Simüle edilecek Müşteri ID'si girin (örn: 1, 101, 201, 401, q=çıkış): ").strip()
                if user_input.lower() == 'q': break

                is_text_mode = False
                if user_input.lower() == 'test':
                    is_text_mode = True
                    user_input = input(f"(Sistem) TEST Modu. Müşteri ID'si girin: ").strip()

                current_customer_id = user_input
            
            customer_data = db.get(current_customer_id)
            if not customer_data:
                print(f"(Sistem) HATA: {current_customer_id} ID'li müşteri bulunamadı.")
                current_customer_id = None; continue
                
            print(f"(Sistem) Müşteri '{customer_data['firstName']}' (Durum: {customer_data['deliveryStatus']}) simüle ediliyor.")

            user_query = ""
            
            if is_text_mode:
                # Test modu aktifse, eski usül metin girişi al
                user_query = input(f"Soru (TEST Metni): ").strip().lower()
            else:
                # Hazır olduğumu göstermek için kısa bir ses çalıyorum (opsiyonel)
                start_sound = audio.get_static_audio("start_listening")
                audio.play_audio_segment(start_sound)
                
                user_query = stt.listen_and_transcribe()
                
                if user_query:
                    print(f"(Sistem) STT Sonucu: '{user_query}'")
                else:
                    print("(Sistem) Boş veya anlaşılamayan ses alındı, döngü başa alınıyor.")
                    continue

            # ---------------------------------------------------

            if not user_query: continue
            if user_query == 'q': break
            if user_query == 'exit': 
                current_customer_id = None
                is_text_mode = False # Modu sıfırla
                continue

            query_start_time = time.time()

            intent, score = nlu.find_intent(user_query)
            if intent == "INTENT_DELIVERY_TIME": intent = "INTENT_STATUS_TRACKING"

            response_flow = []
            
            # (Kalan kodunuzun bu kısmı (Cevap Şablonu Bulma) aynı kalıyor)
            original_flow_list = [] 
            
            if intent in templates["intent_responses"]:
                intent_template = templates["intent_responses"][intent]
                if intent == "INTENT_STATUS_TRACKING":
                    customer_status = customer_data["deliveryStatus"]
                    if customer_status in intent_template:
                        if customer_status == "DELIVERY_FAILED":
                            if customer_data.get("rescheduledDeliveryDate"):
                                original_flow_list = intent_template[customer_status]["with_reschedule"].copy() 
                            else:
                                original_flow_list = intent_template[customer_status]["no_reschedule"].copy()
                        else:
                            original_flow_list = intent_template[customer_status].copy() 
                else:
                    original_flow_list = intent_template.get("default", []).copy()
            
            if not original_flow_list:
                print("(Sistem) Uyarı: Uygun cevap şablonu bulunamadı. Fallback oynatılıyor.")
                original_flow_list = templates["general_flow"]["fallback_cannot_understand"].copy()
                
            response_flow = original_flow_list
            
            print("\n--- Cevap Akışı Başlıyor ---")
            fcr_token = templates["general_flow"]["closing_fcr"][0].copy() 

            current_audio_segment = None
            prepare_next_thread = None
            prepare_next_result = {} 

            if response_flow: 
                prepare_next_thread = threading.Thread(
                    target=lambda: prepare_next_result.update({
                        "audio": get_audio_job(response_flow[0], customer_data, audio)
                    })
                )
                prepare_next_thread.start()

            for i in range(len(response_flow)):
                if prepare_next_thread:
                    prepare_next_thread.join() 
                    current_audio_segment = prepare_next_result.get("audio")

                prepare_next_thread = None 
                if i + 1 < len(response_flow):
                    prepare_next_result = {} 
                    prepare_next_thread = threading.Thread(
                        target=lambda: prepare_next_result.update({
                            "audio": get_audio_job(response_flow[i+1], customer_data, audio)
                        })
                    )
                    prepare_next_thread.start() 
                
                if current_audio_segment:
                    print(f"[Ses (Oynatılıyor)] Token {i}: {response_flow[i].get('key') or response_flow[i].get('value')}")
                    audio.play_audio_segment(current_audio_segment)
                else:
                    print(f"[Ses] Uyarı: Token {i} ({response_flow[i].get('key') or response_flow[i].get('value')}) için ses üretilemedi/yüklendi.")

            # --- DÖNGÜ BİTTİ ---
            
            print(f"[Ses (Hazırlanıyor)] Son Token: {fcr_token.get('key')}")
            fcr_audio_segment = get_audio_job(fcr_token, customer_data, audio)
            if fcr_audio_segment:
                print(f"[Ses (Oynatılıyor)] Son Token: {fcr_token.get('key')}")
                audio.play_audio_segment(fcr_audio_segment)
            else:
                 print(f"[Ses] Uyarı: Son token ({fcr_token.get('key')}) için ses üretilemedi/yüklendi.")

            total_latency = time.time() - query_start_time
            print(f"--- Sorgu Tamamlandı (Toplam Süre: {total_latency:.2f}s) ---")

        except (KeyboardInterrupt, EOFError):
            print("\n(Sistem) Çıkış yapılıyor...")
            break
        except Exception as e:
            print(f"\n(Sistem) BEKLENMEDİK HATA: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    # --- Dosya Yolu Kontrolleri ---
    # (Tüm eski kontrolleriniz aynı kalıyor)
    if not (os.path.exists(PIPER_MODEL) and os.path.exists(PIPER_CONFIG)):
        print(f"HATA: Piper model/config dosyaları bulunamadı:")
        print(f"  Model: {os.path.abspath(PIPER_MODEL)}")
        print(f"  Config: {os.path.abspath(PIPER_CONFIG)}")
        print("Lütfen script içindeki PIPER_MODEL ve PIPER_CONFIG yollarını güncelleyin.")
        sys.exit(1)
    if not (os.path.exists(FAISS_FILE) and os.path.exists(METADATA_FILE)):
        print(f"HATA: NLU dosyaları bulunamadı:")
        print(f"  FAISS: {os.path.abspath(FAISS_FILE)}")
        print(f"  Metadata: {os.path.abspath(METADATA_FILE)}")
        sys.exit(1)
    if not os.path.exists(FAKE_DB_FILE):
        print(f"HATA: Fake database bulunamadı: {os.path.abspath(FAKE_DB_FILE)}")
        sys.exit(1)
    if not os.path.exists(TEMPLATES_FILE):
        print(f"HATA: Cevap şablonları bulunamadı: {os.path.abspath(TEMPLATES_FILE)}")
        sys.exit(1)
    if not os.path.exists(STATIC_AUDIO_DIR):
        print(f"HATA: Statik ses klasörü bulunamadı: {os.path.abspath(STATIC_AUDIO_DIR)}")
        print("Lütfen 'generate_static_audio_piper.py' script'ini çalıştırdığınızdan emin olun.")
        sys.exit(1)

    main()