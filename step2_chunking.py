from pypdf import PdfReader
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
