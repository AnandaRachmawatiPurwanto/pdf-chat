# PDF Chat Assistant with Page Citations

Upload any PDF, ask questions about it, and get answers that cite the page they came from, like `[hal. 8]`. Everything runs locally and for free: no API key, no internet needed after setup.

Built from scratch as a hands-on learning project on the paper *Attention Is All You Need* (Vaswani et al., 2017), working step by step through the five stages of a RAG (Retrieval-Augmented Generation) pipeline.

I wrote stages 1–4 myself while learning each concept. Stage 5 and the Streamlit app (`rag.py`, `app.py`) were written with AI assistance.

## Quick start

You need Python 3.12 and [Ollama](https://ollama.com).

```bash
git clone <this-repo-url>
cd pdf-chat
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull gemma3
streamlit run app.py
```

Your browser opens the app. Upload a PDF in the sidebar and start asking. Make sure the Ollama app is running.

The web app (`app.py`) shows each answer with highlighted page citations, the pages that were sent to the model, a warning when the model cites a page it was never given, and an expandable list of the source chunks with their similarity scores. Chat history resets when you upload a different PDF.

> Scanned PDFs (images without a text layer) won't work: the text has to be selectable.

## Demo (terminal version)

```
Tanya (Enter kosong = keluar): How long did it take to train the big model?

Big model dilatih selama 300.000 langkah atau 3,5 hari [hal. 7].
Untuk melatih model besar, 8 GPU NVIDIA P100 digunakan [hal. 7].
Waktu pelatihan untuk setiap langkah pada model dasar adalah sekitar 0,4 detik [hal. 7].
Model besar membutuhkan waktu 1,0 detik untuk setiap langkah [hal. 7].

Kartu yang dikirim ke AI dari halaman: [7, 8]
```

When the answer is not in the document, the assistant says so instead of making something up:

```
Tanya (Enter kosong = keluar): What is the capital of France?

Tidak ditemukan di dokumen.
```

And when the model cites a page it was never given, the citation checker catches it:

```
Tanya (Enter kosong = keluar): what the paper telling about?

... the paper cites several research papers related to attention models [hal. 12, 26, 27, 28 & 29]

Kartu yang dikirim ke AI dari halaman: [9, 12, 13, 14]
PERINGATAN: AI mengutip halaman yang tidak dikirim: [26, 27, 28]
```

(The paper has only 15 pages. The model mistook bibliography reference numbers like `[26]` for page numbers.)

## How it works

```mermaid
flowchart LR
    A[PDF] -->|1. Read per page| B[15 pages<br/>with page numbers]
    B -->|2. Chunk| C[67 chunks<br/>800 chars, 150 overlap]
    C -->|3. Embed| D[vektor.npy<br/>67 × 384]
    Q[Question] -->|embed| E
    D --> E[4. Search<br/>cosine similarity, top-4]
    E -->|5. Prompt + LLM| F[Answer with<br/>page citations]
    F --> G[Citation checker]
```

| Stage | What happens | File |
|---|---|---|
| 1. Read | Extract text page by page with `pypdf`, keeping the page number with each page's text. This is what makes citations possible later. | `baca_pdf.py` |
| 2. Chunk | Split each page into 800-character chunks with 150 characters of overlap, so a sentence cut at a boundary still appears whole in one chunk. Each chunk inherits its page number. | `step2_chunking.py`, `kartu.py` |
| 3. Embed | Turn each chunk into a 384-number vector with `all-MiniLM-L6-v2` (runs locally). Saved to `vektor.npy` so it's computed only once. | `step3_embedding.py` |
| 4. Search | Embed the question with the same model, score it against all 67 chunks with cosine similarity, take the top 4. | `step4_cari.py` |
| 5. Answer | Label each chunk with `[hal. X]`, wrap them in a prompt with strict rules, and send it to `gemma3` via Ollama. Then check that every cited page was actually among the chunks sent. | `step5_jawab.py` |

## Project structure

```
pdf-chat/
├── app.py               # Streamlit web app: upload your own PDF and chat
├── rag.py               # the RAG engine used by app.py (stages 1–5 as functions)
├── requirements.txt
│
│   Learning steps, one file per stage (terminal, uses the Attention paper):
├── baca_pdf.py          # stage 1: read the PDF page by page
├── step2_chunking.py    # stage 2: chunking experiment with printouts
├── kartu.py             # stage 1 + 2 as a reusable module: `from kartu import chunks`
├── step3_embedding.py   # stage 3: build and save embeddings
├── vektor.npy           # saved embeddings (67 × 384)
├── step4_cari.py        # stage 4: interactive semantic search
└── step5_jawab.py       # stage 5: full assistant with citations + checker
```

## Running the learning steps (terminal)

After the Quick start setup, download the paper from [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762) and save it in this folder as `attention.pdf` (or change `PDF_PATH` in `kartu.py`). Then:

```bash
python step3_embedding.py   # once: builds vektor.npy
python step5_jawab.py       # ask questions; press Enter on an empty line to quit
```

## Design decisions

- **Page numbers are attached at stage 1, not later.** If all the text were joined into one string, page information would be lost for good.
- **Chunk size 800, overlap 150.** Small enough that search lands on a specific paragraph, large enough to keep context. Splitting by characters can cut words in half (one chunk starts with `gned`, the end of "aligned"), which is why overlap matters.
- **Top-4 retrieval instead of top-1.** The best match is sometimes wrong; taking four gives the right chunk a better chance of being included.
- **Strict prompt rules.** Answer only from the given chunks, end every sentence with `[hal. X]`, and say "Tidak ditemukan di dokumen." when the answer isn't there.
- **Citation checker.** The model's output is not trusted blindly: page numbers it cites are extracted with a regex and compared with the pages actually sent.
- **Fully local.** `all-MiniLM-L6-v2` for embeddings and `gemma3` (3.3 GB) through Ollama for generation. Free and works offline, at the cost of a smaller, less obedient model.

## Known limitations

Found by testing, not just in theory:

- **Summary questions are weak.** "What is this paper about?" retrieves 4 chunks from pages 9–14 instead of the abstract on page 1. RAG only sees a few chunks, never the whole document.
- **Short, vague questions retrieve poorly.** For "what is transformer", the abstract (the best answer) ranked 14th of 67 with a score of 0.24; the top score was only 0.40. A low top score is a useful warning sign.
- **No conversation memory.** Each question is independent, so follow-ups like "so what..." or "why should I learn about this" lose their meaning, and the model answers something unrelated with confidence.
- **A correct citation is not a correct answer.** The cited page can genuinely contain the information while the answer still misses the question.
- **The embedding model is English-centric.** Questions in Indonesian retrieve noticeably worse than the same question in English.
- **The small LLM doesn't always follow instructions.** It sometimes answers in English despite being told to use Indonesian, or adds "Tidak ditemukan di dokumen." after a valid answer.
- **Character-based chunking ignores sentence boundaries,** and page footers (like the page number `15`) end up inside chunks as noise.

## What I learned

- How a RAG pipeline is built end to end, and why each stage exists
- Embeddings measure similarity of meaning, not shared words ("A cat is sleeping on the sofa" vs "A kitten naps on the couch" scores 0.73 with no words in common)
- Prompt design for grounded answers, and why model output still needs checking
- Debugging Python errors: `KeyError`, `ImportError`, `SyntaxError`, `IndentationError`

## Next steps

- [x] Streamlit chat interface with upload-your-own-PDF
- [ ] Conversation memory, so follow-up questions keep their context
- [ ] Always include the abstract for summary-type questions
- [ ] Hybrid search (keyword + embedding) and a multilingual embedding model
- [ ] Sentence-aware chunking and footer cleanup

## Tech stack

Python 3.12 · pypdf · sentence-transformers (`all-MiniLM-L6-v2`) · NumPy · Ollama (`gemma3`) · Streamlit
