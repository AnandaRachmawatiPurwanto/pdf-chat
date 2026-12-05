import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
from kartu import chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

vektor = np.load("vektor.npy")

def cari(pertanyaan, k=3):
    vq = model.encode(pertanyaan)
    skor = cos_sim(vq, vektor)[0].numpy()
    urutan = np.argsort(-skor)[:k]
    return [(chunks[i], skor[i]) for i in urutan]

while True:
    pertanyaan = input("\nTanya (Enter kosong = keluar): ")
    if pertanyaan == "":
        break
    for kartu, s in cari(pertanyaan):
        cuplikan = " ".join(kartu["text"].split())[:120]
        print(f"  [hal. {kartu['page']}] skor {s:.2f} | {cuplikan}...")


