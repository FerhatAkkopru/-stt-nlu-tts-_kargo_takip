import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

FAISS_FILE = "../0_embedding/faiss_index.index"
METADATA_FILE = "../0_embedding/metadata.pkl"

print(f"'{FAISS_FILE}' yükleniyor...")
index = faiss.read_index(FAISS_FILE)

print(f"'{METADATA_FILE}' yükleniyor...")
with open(METADATA_FILE, "rb") as f:
    metadata = pickle.load(f)

# Modeli yüklüyorum
print("e5-large embedding modeli yükleniyor...")
model = SentenceTransformer("intfloat/multilingual-e5-large")
print("Sistem hazır. Test sorularınızı girebilirsiniz (Çıkmak için 'q' yazın).")

def find_intent(user_query):
    
    # 'query:' ön ekini ekliyorum
    query_with_prefix = "query: " + user_query
    
    # 1. Kullanıcı sorusunu vektöre dönüştür
    query_embedding = model.encode([query_with_prefix], convert_to_numpy=True)
    
    # 2. Vektörü L2 normalize et
    faiss.normalize_L2(query_embedding)
    
    # 3. FAISS'te en yakın 1 komşuyu (k=1) ara
    D, I = index.search(query_embedding, k=1)
    
    result_index = I[0][0]
    matched_data = metadata[result_index]
    score = D[0][0]
    intent = matched_data["cevap"]
    matched_question = matched_data["soru"]
    
    return intent, score, matched_question

# Test döngüsü
while True:
    soru = input("\n> Müşteri Sorusu: ")
    if soru.lower() == 'q':
        break
        
    # Ekstra: Gelen soruyu temizlemek her zaman iyidir (küçük harf vb.)
    soru = soru.strip().lower() 
        
    intent, score, matched_question = find_intent(soru)
    
    print("--- NLU SONUCU ---")
    print(f"  Bulunan Niyet (Intent): {intent}")
    print(f"  Benzerlik Skoru: {score:.4f}")
    print(f"  Eşleşen Eğitim Sorusu: {matched_question}")