"""Tampilan chat di browser. Jalankan: streamlit run app.py"""
import hashlib
import re

import ollama
import streamlit as st
from sentence_transformers import SentenceTransformer

import rag
from streamlit import runtime

# Kalau dijalankan pakai "python app.py" (bukan "streamlit run app.py"), kasih tahu cara yang benar.
if not runtime.exists():
    raise SystemExit("App ini harus dijalankan pakai:  streamlit run app.py")

st.set_page_config(page_title="PDF Chat dengan Sitasi", layout="centered")


@st.cache_resource
def muat_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner=False)
def proses_pdf(pdf_bytes):
    chunks, jumlah_halaman = rag.baca_dan_potong(pdf_bytes)
    vektor = rag.buat_vektor(muat_model(), chunks) if chunks else None
    return chunks, vektor, jumlah_halaman


def daftar_model_ollama():
    try:
        # Model embedding (misal nomic-embed-text) nggak bisa dipakai chat, jadi disaring.
        return [m.model for m in ollama.list().models if "embed" not in m.model]
    except Exception:
        return []


def tandai_sitasi(teks):
    """Ubah [hal. 8] jadi label berwarna di tampilan."""
    return re.sub(r"\[(hal\.\s*[\d,&\s]+)\]", r":blue-background[\1]", teks)


def tampilkan_jawaban(pesan):
    st.markdown(tandai_sitasi(pesan["content"]))
    if pesan.get("sumber"):
        st.caption("Kartu yang dikirim ke AI dari halaman: " + ", ".join(str(p) for p in pesan["sumber"]))
    if pesan.get("palsu"):
        st.warning("AI mengutip halaman yang tidak dikirim: " + ", ".join(str(p) for p in pesan["palsu"]))
    if pesan.get("kartu"):
        with st.expander("Lihat potongan sumber"):
            for k in pesan["kartu"]:
                st.markdown(f"**Halaman {k['page']}** · skor kemiripan {k['skor']:.2f}")
                st.text(" ".join(k["text"].split()))


# ---------- Sidebar: upload dokumen ----------
with st.sidebar:
    st.header("Dokumen")
    file = st.file_uploader("Upload PDF", type="pdf")
    model_tersedia = daftar_model_ollama()
    if model_tersedia:
        bawaan = "gemma3:latest" if "gemma3:latest" in model_tersedia else model_tersedia[0]
        llm = st.selectbox("Model Ollama", model_tersedia, index=model_tersedia.index(bawaan))
    else:
        llm = None
        st.error("Ollama belum nyala atau belum ada model. Buka aplikasi Ollama, lalu jalankan: ollama pull gemma3")

st.title("PDF Chat dengan Sitasi")

if file is None:
    st.info("Upload PDF di sidebar kiri untuk mulai. Semua proses jalan di laptopmu sendiri.")
    st.stop()

pdf_bytes = file.getvalue()
kunci = hashlib.md5(pdf_bytes).hexdigest()

with st.spinner("Membaca, memotong, dan membuat embedding..."):
    chunks, vektor, jumlah_halaman = proses_pdf(pdf_bytes)

if not chunks:
    st.error("PDF ini nggak punya teks yang bisa dibaca. Kemungkinan hasil scan (gambar), jadi perlu OCR dulu.")
    st.stop()

st.caption(f"{file.name} · {jumlah_halaman} halaman · {len(chunks)} potongan")

# Riwayat chat disimpan per dokumen: ganti PDF = chat baru.
if st.session_state.get("dokumen") != kunci:
    st.session_state.dokumen = kunci
    st.session_state.pesan = []

for pesan in st.session_state.pesan:
    with st.chat_message(pesan["role"]):
        if pesan["role"] == "user":
            st.markdown(pesan["content"])
        else:
            tampilkan_jawaban(pesan)

pertanyaan = st.chat_input("Tanya sesuatu tentang dokumen ini...", disabled=llm is None)
if pertanyaan:
    st.session_state.pesan.append({"role": "user", "content": pertanyaan})
    with st.chat_message("user"):
        st.markdown(pertanyaan)

    with st.chat_message("assistant"):
        with st.spinner("Mencari dan menyusun jawaban..."):
            hasil = rag.cari(muat_model(), chunks, vektor, pertanyaan)
            try:
                teks, sumber, palsu = rag.jawab(hasil, pertanyaan, llm=llm)
            except Exception as e:
                st.error(f"Gagal menghubungi Ollama: {e}")
                st.stop()
        pesan = {
            "role": "assistant",
            "content": teks,
            "sumber": sorted(sumber),
            "palsu": sorted(palsu),
            "kartu": [{"page": k["page"], "text": k["text"], "skor": s} for k, s in hasil],
        }
        tampilkan_jawaban(pesan)
    st.session_state.pesan.append(pesan)
