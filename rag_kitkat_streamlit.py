import streamlit as st
import re
import faiss
import numpy as np
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------
CHUNK_SIZE_VAR = 600
CHUNK_OVERLAP_VAR = 100
TOP_K_VAR = 3
MIN_SCORE = 0.45 

st.set_page_config(page_title="DFA Manual RAG", layout="wide")
st.title("📚 DFA Manual Q&A Assistant")

# ------------------------------------------------------
# CACHED MODEL LOADING
# ------------------------------------------------------
# We cache these so they don't reload every time you click a button
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    model_name = "microsoft/Phi-3-mini-4k-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    gen = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return gen

with st.spinner("Loading models... (This may take a minute)"):
    embed_model = load_embedding_model()
    gen = load_llm()

# ------------------------------------------------------
# DATA PROCESSING FUNCTIONS
# ------------------------------------------------------
def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()

def chunk_text(text: str, chunk_size=CHUNK_SIZE_VAR, overlap=CHUNK_OVERLAP_VAR):
    text = clean_text(text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0: start = 0
        if end == len(text): break
    return chunks

def process_pdfs(uploaded_files):
    docs_pages = []
    for uploaded_file in uploaded_files:
        # Streamlit uploaded files act like byte streams, which PdfReader accepts
        reader = PdfReader(uploaded_file)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            docs_pages.append({"source": uploaded_file.name, "page": i + 1, "text": text})
            
    chunks = []
    for p in docs_pages:
        for c in chunk_text(p["text"]):
            if c.strip():
                chunks.append({"source": p["source"], "page": p["page"], "text": c})
    return chunks

def create_faiss_index(chunks):
    texts = [c["text"] for c in chunks]
    emb = embed_model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    return index

def retrieve(query: str, index, chunks, k=TOP_K_VAR):
    q_emb = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        c = chunks[int(idx)]
        results.append({**c, "score": float(score)})
    return results

# ------------------------------------------------------
# SESSION STATE INITIALIZATION
# ------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None

# ------------------------------------------------------
# SIDEBAR UI (File Uploading)
# ------------------------------------------------------
with st.sidebar:
    st.header("Document Upload")
    uploaded_files = st.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Extracting text and building index..."):
                chunks = process_pdfs(uploaded_files)
                index = create_faiss_index(chunks)
                
                # Save to session state
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.success(f"Processed {len(uploaded_files)} files. Created {len(chunks)} chunks!")
        else:
            st.warning("Please upload at least one PDF.")

# ------------------------------------------------------
# MAIN CHAT UI
# ------------------------------------------------------
# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg:
            with st.expander("View Citations"):
                for cite in msg["citations"]:
                    st.write(f"- **{cite['source']}** (Page {cite['page']}) | *Score: {cite['score']:.3f}*")

# Chat input
if prompt := st.chat_input("Ask a question about the DFA manual..."):
    if st.session_state.index is None:
        st.error("Please upload and process documents first!")
    else:
        # Add user prompt to chat history and display it
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                hits = retrieve(prompt, st.session_state.index, st.session_state.chunks, k=TOP_K_VAR)
                
                if not hits or hits[0]["score"] < MIN_SCORE:
                    resp = "I don't know based on the provided PDFs. The requested information is not in the manual."
                else:
                    context_text = "\n\n".join([f"[{i+1}] (Source: {h['source']}, page {h['page']}) {h['text']}" for i, h in enumerate(hits)])
                    
                    llm_prompt = f"""<|system|>
          You are a helpful assistant. Use ONLY the context provided to answer.
          Provide a direct, concise answer. If the info is missing, say you don't know.
          STOP immediately after answering.<|end|>
          <|user|>
          Context:
          {context_text}

          Question: {prompt}<|end|>
          <|assistant|>"""

                    raw_gen = gen(llm_prompt, max_new_tokens=250, do_sample=False)[0]["generated_text"]
                    
                    if "<|assistant|>" in raw_gen:
                        resp_portion = raw_gen.split("<|assistant|>")[-1].strip()
                    else:
                        resp_portion = raw_gen[len(llm_prompt):].strip()

                    resp = resp_portion.split("Question:")[0].split("<|user|>")[0].split("Answer:")[0].strip()

                st.markdown(resp)
                
                if hits and hits[0]["score"] >= MIN_SCORE:
                    with st.expander("View Citations"):
                        for cite in hits:
                            st.write(f"- **{cite['source']}** (Page {cite['page']}) | *Score: {cite['score']:.3f}*")
                            
        # Save assistant response to state
        st.session_state.messages.append({
            "role": "assistant", 
            "content": resp,
            "citations": hits if hits and hits[0]["score"] >= MIN_SCORE else []
        })