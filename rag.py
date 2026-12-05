"""Mesin RAG: dipakai oleh app.py. Isinya tahap 1 sampai 5 dalam bentuk fungsi."""
import io
import re

import numpy as np
import ollama
from pypdf import PdfReader
from sentence_transformers.util import cos_sim

CHUNK_SIZE = 800
OVERLAP = 150
TOP_K = 4


def potong(text, size=CHUNK_SIZE, overlap=OVERLAP):
    hasil = []
    start = 0
    while start < len(text):
        end = start + size
        hasil.append(text[start:end])
        start = end - overlap
    return hasil


def baca_dan_potong(pdf_bytes):
    """Tahap 1 + 2: PDF (dalam bentuk bytes) -> daftar kartu {page, text}."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        for potongan in potong(text):
            if potongan.strip():
                chunks.append({"page": i + 1, "text": potongan})
    return chunks, len(reader.pages)


def buat_vektor(model, chunks):
    """Tahap 3: tiap kartu -> 384 angka."""
    return model.encode([c["text"] for c in chunks])


def cari(model, chunks, vektor, pertanyaan, k=TOP_K):
    """Tahap 4: ambil k kartu paling mirip dengan pertanyaan."""
    vq = model.encode(pertanyaan)
    skor = cos_sim(vq, vektor)[0].numpy()
    urutan = np.argsort(-skor)[:k]
    return [(chunks[i], float(skor[i])) for i in urutan]


def halaman_dikutip(teks):
    """Ambil semua nomor halaman dari pola seperti [hal. 3], [hal. 5, 10], [hal. 13 & 14]."""
    hasil = set()
    for grup in re.findall(r"hal\.\s*([\d,&\s]+)", teks):
        for h in re.findall(r"\d+", grup):
            hasil.add(int(h))
    return hasil


def jawab(hasil, pertanyaan, llm="gemma3"):
    """Tahap 5: kartu + aturan + pertanyaan -> jawaban bersitasi dari LLM lokal."""
    konteks = "\n\n".join(f"[hal. {k['page']}]\n{k['text']}" for k, s in hasil)
    prompt = f"""Jawab pertanyaan HANYA berdasarkan potongan dokumen di bawah.
Setiap kalimat jawaban harus diakhiri sitasi halaman, contoh: [hal. 3].
Kalau jawabannya tidak ada di potongan, bilang: "Tidak ditemukan di dokumen."
Jawab dalam bahasa yang sama dengan pertanyaan, maksimal 4 kalimat.

POTONGAN DOKUMEN:
{konteks}

PERTANYAAN: {pertanyaan}"""
    respon = ollama.chat(model=llm, messages=[{"role": "user", "content": prompt}])
    teks = respon["message"]["content"]
    sumber = {k["page"] for k, s in hasil}
    palsu = halaman_dikutip(teks) - sumber
    return teks, sumber, palsu
