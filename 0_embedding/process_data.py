import json
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_JSON = "datas.json"
EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.pkl"
FAISS_FILE = "faiss_index.index"

def load_data_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_faiss_index(embeddings):
    # Kodunuzdaki gibi normalize_L2 ve IndexFlatIP (Kosinüs Benzerliği için)
    faiss.normalize_L2(embeddings)
    # Yeni model 1024 boyutlu vektör üretecek (eskisi 384 idi)
    index = faiss.IndexFlatIP(embeddings.shape[1]) 
    index.add(embeddings)
    faiss.write_index(index, FAISS_FILE)
    print(f"FAISS index '{FAISS_FILE}' dosyasına kaydedildi.")

def main():
# Modeli yüklüyorum (ilk sefer uzun sürebilir)
print("e5-large yükleniyor...")
    model = SentenceTransformer("intfloat/multilingual-e5-large")
    
    data = load_data_from_json(DATA_JSON)
    
    sorular = [item["soru"] for item in data]
    
# 'passage:' ön ekini ekliyorum
print("'passage:' ön ekini ekliyorum...")
    sorular_with_prefix = ["passage: " + soru for soru in sorular]
    
    # Yeni modelle ve ön eklerle embedding oluştur
    print("Embeddingler oluşturuluyor...")
    embeddings = model.encode(sorular_with_prefix, convert_to_numpy=True, show_progress_bar=True)
    
    # Metadata'da bir değişiklik yok
    metadata = [{"id": item["id"], "soru": item["soru"], "cevap": item["cevap"]} for item in data]

    np.save(EMBEDDINGS_FILE, embeddings)
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata, f)

    print(f"{len(sorular)} soru embedlendi ve metadata '{METADATA_FILE}' dosyasına kaydedildi.")
    
    # FAISS indeksini oluştur
    build_faiss_index(embeddings)

if __name__ == "__main__":
    main()