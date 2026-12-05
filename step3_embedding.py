from pypdf import PdfReader
import numpy as np



PDF_PATH = "attention.pdf"  # the paper, saved in this folder
reader = PdfReader(PDF_PATH)
pages = []
CHUNK_SIZE = 800
OVERLAP = 150

for i, page in enumerate(reader.pages):
    text = page.extract_text()
    pages.append({"page": i + 1, "text": text})

def potong(text, size, overlap):
    hasil = []
    start = 0
    while start < len(text):
        end = start + size
        hasil.append(text[start:end])
        start = end - overlap   
    
    return hasil

chunks = []

for p in pages:
    for c in potong(p["text"], CHUNK_SIZE, OVERLAP):
        chunks.append({"id": len(chunks), "page": p["page"], "text": c})

print("Jumlah halaman:", len(pages))
print("Jumlah potongan:", len(chunks))

    
c = chunks[10]
print(f"Potongan {c['id']} dari halaman {c['page']}:")
print(c["text"][:200], "...")

print(chunks[11]["text"][:150])
print("Sama persis?", chunks[10]["text"][-150:] == chunks[11]["text"][:150])


from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
teks_kartu = [c["text"] for c in chunks]
vektor = model.encode(teks_kartu)

print("Bentuk vektor:", vektor.shape)
print("10 angka pertama kartu #0:", np.round(vektor[0][:10], 3))

np.save("vektor.npy", vektor)
print("Tersimpan ke vektor.npy")

contoh = ["A cat is sleeping on the sofa",
          "A kitten naps on the couch",
          "The stock market fell today"]

v = model.encode(contoh)
#cos_sim (cosine similarity) = alat ukur kemiripan dua vektor. Hasilnya 1 kalau searah (mirip), sekitar 0 kalau nggak nyambung.
from sentence_transformers.util import cos_sim
print(f"Kesamaan cat vs kitten: {cos_sim(v[0], v[1]).item():.3f} (mirip)")
print(f"Kesamaan cat vs stock: {cos_sim(v[0], v[2]).item():.3f} (beda)")

print("kucing vs anak kucing:", round(float(cos_sim(v[0], v[1])), 2))
print("kucing vs pasar saham:", round(float(cos_sim(v[0], v[2])), 2))