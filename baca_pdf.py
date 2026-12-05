from pypdf import PdfReader
PDF_PATH = "attention.pdf"  # the paper, saved in this folder
reader = PdfReader(PDF_PATH)
pages = []
for i, page in enumerate(reader.pages):
    text = page.extract_text()
    pages.append({"page": i + 1, "text": text})
print("jumlah halaman: ", len(pages))

print("--- Halaman 1 (300 huruf pertama) ---")
print(pages[0]["text"][:300])
print("--- Halaman 3 ---")
print(pages[2]["text"][:300])
print("--- Halaman terakhir (100 huruf terakhir) ---")
print(pages[-1]["text"][-100:])