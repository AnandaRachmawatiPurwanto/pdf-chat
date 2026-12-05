import re
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
from kartu import chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
vektor = np.load("vektor.npy")
LLM = "gemma3"

def cari(pertanyaan, k=4):
    vq = model.encode(pertanyaan)
    skor = cos_sim(vq, vektor)[0].numpy()
    urutan = np.argsort(-skor)[:k]
    return [(chunks[i], skor[i]) for i in urutan]

def jawab(pertanyaan):
    hasil = cari(pertanyaan)
    konteks = "\n\n".join(f"[hal. {k['page']}]\n{k['text']}" for k, s in hasil)
    prompt = f"""Jawab pertanyaan HANYA berdasarkan potongan dokumen di bawah.
Setiap kalimat jawaban harus diakhiri sitasi halaman, contoh: [hal. 3].
Kalau jawabannya tidak ada di potongan, bilang: "Tidak ditemukan di dokumen."
Jawab dalam bahasa Indonesia, maksimal 4 kalimat.

POTONGAN DOKUMEN:
{konteks}

PERTANYAAN: {pertanyaan}"""
    respon = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}])
    teks = respon["message"]["content"]
    halaman_sumber = {k["page"] for k, s in hasil}
    halaman_dikutip = set()
    for grup in re.findall(r"hal\.\s*([\d,\s]+)", teks):
        for h in re.findall(r"\d+", grup):
            halaman_dikutip.add(int(h))
    return teks, halaman_sumber, halaman_dikutip

while True:
    pertanyaan = input("\nTanya (Enter kosong = keluar): ")
    if pertanyaan == "":
        break
    teks, sumber, dikutip = jawab(pertanyaan)
    print("\n" + teks)
    print(f"\nKartu yang dikirim ke AI dari halaman: {sorted(sumber)}")
    palsu = dikutip - sumber
    if palsu:
        print(f"PERINGATAN: AI mengutip halaman yang tidak dikirim: {sorted(palsu)}")
