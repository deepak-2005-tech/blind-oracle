import os
import sys
import base64
import threading
from typing import List, Optional, Dict

# UI & Graphics
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

# Document Ingestion Libraries
import docx
from pypdf import PdfReader
import numpy as np

# Ollama & LangChain Core
import ollama
from langchain_core.documents import Document

try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    from langchain_community.embeddings import OllamaEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


def log(msg: str):
    """Guaranteed terminal flush to trace execution."""
    print(f"[BlindOracle] {msg}")
    sys.stdout.flush()


def resource_path(relative_path: str) -> str:
    """Safe resource resolution for dev environment and PyInstaller bundles."""
    try:
        base_path = sys._MEIPASS  # type: ignore[attr-defined]
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


class ThreadSafeVectorStore:
    """
    Pure Python/NumPy in-memory vector store.
    Completely avoids SQLite/Chroma thread deadlocks and Windows access violations.
    """
    def __init__(self, embeddings_model):
        self.embeddings_model = embeddings_model
        self.documents: List[Document] = []
        self.vectors: Optional[np.ndarray] = None
        self.lock = threading.Lock()

    def add_documents(self, docs: List[Document]):
        if not docs:
            return
        new_vecs = []
        batch_size = 8
        for start in range(0, len(docs), batch_size):
            batch_docs = docs[start:start + batch_size]
            texts = [doc.page_content for doc in batch_docs]
            new_vecs.extend(self.embeddings_model.embed_documents(texts))

        new_arr = np.array(new_vecs, dtype=np.float32)

        with self.lock:
            self.documents.extend(docs)
            if self.vectors is None:
                self.vectors = new_arr
            else:
                self.vectors = np.vstack([self.vectors, new_arr])

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        with self.lock:
            if self.vectors is None or len(self.documents) == 0:
                return []
            
            q_vec = np.array(self.embeddings_model.embed_query(query), dtype=np.float32)
            
            # Cosine similarity calculation
            norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q_vec)
            norms[norms == 0] = 1e-10
            scores = np.dot(self.vectors, q_vec) / norms
            
            top_k_indices = np.argsort(scores)[::-1][:min(k, len(self.documents))]
            return [self.documents[i] for i in top_k_indices]

    def remove_by_source(self, filename: str):
        with self.lock:
            retained_indices = [
                i for i, d in enumerate(self.documents)
                if os.path.basename(d.metadata.get("source", "")) != filename
            ]
            if len(retained_indices) == 0:
                self.documents = []
                self.vectors = None
            else:
                self.documents = [self.documents[i] for i in retained_indices]
                if self.vectors is not None:
                    self.vectors = self.vectors[retained_indices]


class DocumentProcessor:
    def __init__(self, vision_model: str = "llava"):
        self.vision_model = vision_model
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""]
        )

    @staticmethod
    def encode_image(image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def process_image(self, file_path: str) -> List[Document]:
        b64_img = self.encode_image(file_path)

        prompt = (
            "Examine this image comprehensively. Explain what this image depicts, "
            "including all diagrams, flowcharts, technical schematics, graphs, tables, "
            "visual relationships, and visible text. Provide a complete, structured semantic "
            "summary so that this document can be retrieved, queried, and cross-referenced."
        )

        response = ollama.generate(
            model=self.vision_model,
            prompt=prompt,
            images=[b64_img]
        )
        explanation = response.get("response", "No visual interpretation generated.")

        doc_content = (
            f"[Visual Document: {os.path.basename(file_path)}]\n"
            f"File Path: {file_path}\n"
            f"Semantic Interpretation:\n{explanation}"
        )
        return [Document(page_content=doc_content, metadata={"source": file_path, "type": "image"})]

    def process_pdf(self, file_path: str) -> List[Document]:
        reader = PdfReader(file_path)
        extracted = []
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                extracted.append(Document(page_content=text, metadata={"source": file_path, "page": idx + 1, "type": "pdf"}))
        if not extracted:
            raise ValueError("No extractable text found in PDF.")
        return self.text_splitter.split_documents(extracted)

    def process_docx(self, file_path: str) -> List[Document]:
        if file_path.lower().endswith(".doc") and not file_path.lower().endswith(".docx"):
            raise ValueError("Legacy binary Word (.doc) is not supported. Save as modern .docx format.")

        doc = docx.Document(file_path)
        full_text = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_data = [c.text.strip() for c in row.cells if c.text.strip()]
                if row_data:
                    full_text.append(" | ".join(row_data))
        content = "\n".join(full_text)
        if not content.strip():
            raise ValueError("Word document is empty.")
        return self.text_splitter.split_documents([Document(page_content=content, metadata={"source": file_path, "type": "docx"})])

    def process_txt(self, file_path: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if not content.strip():
            raise ValueError("Text file is empty.")
        return self.text_splitter.split_documents([Document(page_content=content, metadata={"source": file_path, "type": "txt"})])

    def load_file(self, file_path: str) -> List[Document]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"]:
            return self.process_image(file_path)
        elif ext == ".pdf":
            return self.process_pdf(file_path)
        elif ext in [".docx", ".doc"]:
            return self.process_docx(file_path)
        elif ext in [".txt", ".md", ".csv"]:
            return self.process_txt(file_path)
        else:
            raise ValueError(f"Unsupported format: {ext}")


class BlindOracleApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Blind Oracle - Offline Multimodal AI Assistant")
        self.geometry("1260x800")
        self.minsize(1050, 700)

        # Icon safely loaded
        icon_p = resource_path("app_icon.ico")
        if os.path.exists(icon_p):
            try:
                self.iconbitmap(icon_p)
            except Exception:
                pass

        # Models
        self.text_model = "llama3"
        self.vision_model = "llava"
        self.embed_model = "nomic-embed-text"

        # Engines & Vectors
        self.doc_processor = DocumentProcessor(vision_model=self.vision_model)
        self.embeddings = OllamaEmbeddings(model=self.embed_model)
        self.vectorstore = ThreadSafeVectorStore(self.embeddings)

        self.uploaded_cards: Dict[str, dict] = {}
        self.is_indexing = False
        self.is_generating = False
        self.stop_requested = threading.Event()

        self._init_layout()
        self._build_sidebar()
        self._build_chat_panel()

        self.after(500, self.check_ollama_status)

    def check_ollama_status(self):
        try:
            ollama.list()
            log("Ollama connection verified.")
        except Exception as e:
            messagebox.showwarning(
                "Ollama Not Detected",
                f"Could not connect to Ollama. Make sure Ollama is running.\n\nDetails: {e}"
            )

    def _init_layout(self):
        self.grid_columnconfigure(0, weight=1, minsize=380)
        self.grid_columnconfigure(1, weight=4)
        self.grid_rowconfigure(0, weight=1)

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, corner_radius=14, fg_color="#18181b")
        sidebar.grid(row=0, column=0, padx=(15, 10), pady=15, sticky="nsew")

        lbl_title = ctk.CTkLabel(sidebar, text="Blind Oracle", font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"))
        lbl_title.pack(pady=(18, 2), padx=15, anchor="w")

        lbl_subtitle = ctk.CTkLabel(sidebar, text="Offline Multimodal Assistant", font=ctk.CTkFont(family="Segoe UI", size=12), text_color="#a1a1aa")
        lbl_subtitle.pack(pady=(0, 15), padx=15, anchor="w")

        btn_box = ctk.CTkFrame(sidebar, fg_color="transparent")
        btn_box.pack(fill="x", padx=15, pady=(0, 10))

        self.btn_load_doc = ctk.CTkButton(btn_box, text="📄 Add Document", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), command=self.select_documents, height=36)
        self.btn_load_doc.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_load_img = ctk.CTkButton(btn_box, text="🖼️ Add Image", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), command=self.select_images, fg_color="#4f46e5", hover_color="#4338ca", height=36)
        self.btn_load_img.pack(side="left", fill="x", expand=True, padx=(4, 0))

        preview_frame = ctk.CTkFrame(sidebar, fg_color="#27272a", corner_radius=8)
        preview_frame.pack(padx=15, pady=6, fill="x")

        lbl_prev = ctk.CTkLabel(preview_frame, text="Recent Image Preview", font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), text_color="#d4d4d8")
        lbl_prev.pack(pady=(6, 2))

        self.img_preview_box = ctk.CTkLabel(preview_frame, text="No Image Selected", height=110, text_color="#71717a")
        self.img_preview_box.pack(pady=6, padx=8, fill="both")

        self.lbl_process_step = ctk.CTkLabel(sidebar, text="System Ready", font=ctk.CTkFont(family="Segoe UI", size=11), text_color="#a1a1aa", anchor="w")
        self.lbl_process_step.pack(padx=15, pady=(4, 4), fill="x")

        self.lbl_repo = ctk.CTkLabel(sidebar, text="Uploaded Documents & Files (0):", font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), anchor="w")
        self.lbl_repo.pack(padx=15, pady=(6, 4), fill="x")

        self.doc_scrollable = ctk.CTkScrollableFrame(sidebar, fg_color="#09090b", corner_radius=8, scrollbar_button_color="#27272a")
        self.doc_scrollable.pack(padx=15, pady=5, fill="both", expand=True)

        self.lbl_status = ctk.CTkLabel(sidebar, text="Ready • Free Chat Mode", text_color="#22c55e", font=ctk.CTkFont(family="Segoe UI", size=12), wraplength=340, justify="left")
        self.lbl_status.pack(padx=15, pady=12, anchor="w")

    def _build_chat_panel(self):
        chat_container = ctk.CTkFrame(self, corner_radius=14, fg_color="#18181b")
        chat_container.grid(row=0, column=1, padx=(5, 15), pady=15, sticky="nsew")
        chat_container.grid_rowconfigure(0, weight=1)
        chat_container.grid_columnconfigure(0, weight=1)

        self.chat_history = ctk.CTkTextbox(chat_container, fg_color="#09090b", font=ctk.CTkFont(family="Segoe UI", size=14), wrap="word", corner_radius=8)
        self.chat_history.grid(row=0, column=0, padx=15, pady=(15, 12), sticky="nsew")
        self.chat_history.configure(state="disabled")

        self._append_message("Blind Oracle", "Hello! You can chat directly, or upload documents and images to query them.")

        prompt_box = ctk.CTkFrame(chat_container, fg_color="transparent")
        prompt_box.grid(row=1, column=0, padx=15, pady=(0, 15), sticky="ew")
        prompt_box.grid_columnconfigure(0, weight=1)

        self.input_query = ctk.CTkEntry(prompt_box, placeholder_text="Ask anything about your files or chat freely...", height=46, font=ctk.CTkFont(family="Segoe UI", size=13))
        self.input_query.grid(row=0, column=0, padx=(0, 10), sticky="ew")
        self.input_query.bind("<Return>", lambda e: self.submit_query())

        self.btn_ask = ctk.CTkButton(prompt_box, text="Ask Oracle", width=110, height=46, font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), command=self.submit_query)
        self.btn_ask.grid(row=0, column=1, padx=(0, 8))

        self.btn_stop = ctk.CTkButton(prompt_box, text="⏹ Stop", width=80, height=46, font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), fg_color="#ef4444", hover_color="#dc2626", command=self.request_stop, state="disabled")
        self.btn_stop.grid(row=0, column=2)

    # ---------------- File Cards ----------------

    def add_card(self, filepath: str):
        fn = os.path.basename(filepath)
        card = ctk.CTkFrame(self.doc_scrollable, fg_color="#1f1f23", corner_radius=8)
        card.pack(fill="x", pady=4, padx=2)
        card.grid_columnconfigure(1, weight=1)

        lbl_icon = ctk.CTkLabel(card, text="📁", font=ctk.CTkFont(size=16))
        lbl_icon.grid(row=0, column=0, rowspan=2, padx=(8, 6), pady=6)

        lbl_name = ctk.CTkLabel(card, text=fn if len(fn) <= 22 else fn[:19] + "...", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"), anchor="w")
        lbl_name.grid(row=0, column=1, sticky="w", pady=(6, 0))

        lbl_status = ctk.CTkLabel(card, text="⏳ Queued", font=ctk.CTkFont(family="Segoe UI", size=10), text_color="#f59e0b", anchor="w")
        lbl_status.grid(row=1, column=1, sticky="w", pady=(0, 6))

        btn_del = ctk.CTkButton(card, text="✕", width=24, height=24, fg_color="transparent", hover_color="#ef4444", text_color="#a1a1aa", command=lambda f=fn: self.remove_card(f))
        btn_del.grid(row=0, column=2, rowspan=2, padx=6)

        self.uploaded_cards[fn] = {"frame": card, "status_label": lbl_status, "ready": False}
        self.lbl_repo.configure(text=f"Uploaded Documents & Files ({len(self.uploaded_cards)}):")

    def update_card(self, fn: str, text: str, is_ready: bool = False, is_error: bool = False):
        if fn in self.uploaded_cards:
            lbl = self.uploaded_cards[fn]["status_label"]
            lbl.configure(text=text, text_color="#ef4444" if is_error else ("#22c55e" if is_ready else "#f59e0b"))
            self.uploaded_cards[fn]["ready"] = is_ready

    def remove_card(self, fn: str):
        if fn in self.uploaded_cards:
            self.uploaded_cards[fn]["frame"].destroy()
            del self.uploaded_cards[fn]
            self.lbl_repo.configure(text=f"Uploaded Documents & Files ({len(self.uploaded_cards)}):")

            self.vectorstore.remove_by_source(fn)
            doc_count = len(self.vectorstore.documents)

            if doc_count > 0:
                self.lbl_status.configure(text=f"Ready • {doc_count} chunks active", text_color="#22c55e")
            else:
                self.lbl_status.configure(text="Ready • Free Chat Mode", text_color="#22c55e")
            self._append_message("Blind Oracle (System)", f"🗑️ Removed '{fn}'.")

    # ---------------- File Upload Flow ----------------

    def select_documents(self):
        paths = filedialog.askopenfilenames(
            filetypes=[("Documents (*.pdf, *.docx, *.txt, *.csv)", "*.pdf;*.docx;*.txt;*.csv;*.md"), ("All Files", "*.*")]
        )
        if paths:
            self.start_ingestion(paths)

    def select_images(self):
        paths = filedialog.askopenfilenames(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.webp;*.tiff"), ("All Files", "*.*")])
        if paths:
            self.render_image_preview(paths[0])
            self.start_ingestion(paths)

    def render_image_preview(self, img_path: str):
        try:
            with Image.open(img_path) as im:
                im_copy = im.copy()
                im_copy.thumbnail((220, 110))
                ctk_img = ctk.CTkImage(light_image=im_copy, dark_image=im_copy, size=im_copy.size)
                self.img_preview_box.configure(image=ctk_img, text="")
        except Exception as e:
            log(f"Preview failed: {e}")
            self.img_preview_box.configure(image=None, text="Preview Failed")

    def start_ingestion(self, filepaths: tuple):
        if self.is_indexing:
            messagebox.showinfo("Busy", "Currently indexing files. Please wait.")
            return

        self.is_indexing = True
        self.btn_load_doc.configure(state="disabled")
        self.btn_load_img.configure(state="disabled")
        self.lbl_status.configure(text="Ingesting & Analyzing files...", text_color="#f59e0b")

        for p in filepaths:
            base_name = os.path.basename(p)
            if base_name not in self.uploaded_cards:
                self.add_card(p)

        threading.Thread(target=self._worker_ingestion, args=(filepaths,), daemon=True).start()

    def _worker_ingestion(self, filepaths: tuple):
        new_docs = []
        for p in filepaths:
            fn = os.path.basename(p)
            try:
                self.after(0, lambda f=fn: self.update_card(f, "⚙ Processing..."))
                self.after(0, lambda f=fn: self.lbl_process_step.configure(text=f"Reading {f}..."))

                docs = self.doc_processor.load_file(p)
                if docs:
                    new_docs.extend(docs)
                    self.after(0, lambda f=fn: self.update_card(f, "✔ Indexed & Ready", is_ready=True))
                else:
                    self.after(0, lambda f=fn: self.update_card(f, "✖ Empty", is_error=True))
            except Exception as e:
                err_msg = str(e)
                log(f"Error loading {fn}: {err_msg}")
                self.after(0, lambda f=fn, err=err_msg: self.update_card(f, f"✖ {err[:25]}", is_error=True))

        if new_docs:
            self.after(0, lambda: self.lbl_process_step.configure(text="Generating embeddings..."))
            try:
                self.vectorstore.add_documents(new_docs)
                log("Embedding and indexing completed safely.")
            except Exception as e:
                log(f"Vector indexing failed: {e}")

        self.after(0, self._finalize_ingestion)

    def _finalize_ingestion(self):
        self.is_indexing = False
        self.btn_load_doc.configure(state="normal")
        self.btn_load_img.configure(state="normal")
        self.lbl_process_step.configure(text="Processing complete.")

        ready_count = sum(1 for c in self.uploaded_cards.values() if c["ready"])
        if ready_count > 0:
            self.lbl_status.configure(text=f"Ready • Document RAG Active ({ready_count} files)", text_color="#22c55e")
            self._append_message("Blind Oracle", "✅ Files analyzed and indexed. Ready for questions!")
        else:
            self.lbl_status.configure(text="Ready • Free Chat Mode", text_color="#22c55e")

    # ---------------- Inference & Q&A ----------------

    def submit_query(self):
        if self.is_generating or self.is_indexing:
            return

        query = self.input_query.get().strip()
        if not query:
            return

        self.input_query.delete(0, "end")
        self._append_message("You", query)

        self.is_generating = True
        self.stop_requested.clear()
        self.btn_ask.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.lbl_status.configure(text="Generating response...", text_color="#f59e0b")

        self._start_stream_block()
        threading.Thread(target=self._worker_generation, args=(query,), daemon=True).start()

    def request_stop(self):
        if self.is_generating:
            self.stop_requested.set()
            self.lbl_status.configure(text="Stopping...", text_color="#ef4444")

    def _worker_generation(self, query: str):
        try:
            retrieved_docs = self.vectorstore.similarity_search(query, k=4)
            if retrieved_docs:
                context = "\n\n---\n\n".join([d.page_content for d in retrieved_docs])
                prompt = (
                    "You are Blind Oracle, an offline multimodal assistant.\n"
                    "Answer using the context below (document text and image analysis). If unknown, say so.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\n"
                    "Answer:"
                )
            else:
                prompt = f"You are Blind Oracle, a helpful offline AI assistant. No documents are loaded, answer directly:\n\nUser: {query}\n\nAssistant:"

            stream = ollama.generate(model=self.text_model, prompt=prompt, stream=True)

            for chunk in stream:
                if self.stop_requested.is_set():
                    self.after(0, lambda: self._stream_token("\n\n[Generation stopped by user]"))
                    break
                token = chunk.get("response", "")
                self.after(0, lambda t=token: self._stream_token(t))

            self.after(0, self._finish_generation)
        except Exception as e:
            err = str(e)
            log(f"Inference error: {err}")
            self.after(0, lambda er=err: self._handle_gen_error(er))

    def _append_message(self, speaker: str, text: str):
        self.chat_history.configure(state="normal")
        self.chat_history.insert("end", f"[{speaker}]\n{text}\n\n")
        self.chat_history.see("end")
        self.chat_history.configure(state="disabled")

    def _start_stream_block(self):
        self.chat_history.configure(state="normal")
        self.chat_history.insert("end", "[Blind Oracle]\n")
        self.chat_history.see("end")
        self.chat_history.configure(state="disabled")

    def _stream_token(self, token: str):
        self.chat_history.configure(state="normal")
        self.chat_history.insert("end", token)
        self.chat_history.see("end")
        self.chat_history.configure(state="disabled")

    def _finish_generation(self):
        self.chat_history.configure(state="normal")
        self.chat_history.insert("end", "\n\n")
        self.chat_history.see("end")
        self.chat_history.configure(state="disabled")

        self.is_generating = False
        self.btn_ask.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        ready_count = sum(1 for c in self.uploaded_cards.values() if c["ready"])
        mode_text = f"Document RAG Active ({ready_count} files)" if ready_count > 0 else "Free Chat Mode"
        self.lbl_status.configure(text=f"Ready • {mode_text}", text_color="#22c55e")

    def _handle_gen_error(self, err_msg: str):
        self._append_message("Blind Oracle (System)", f"Error: {err_msg}")
        self.is_generating = False
        self.btn_ask.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text="Error occurred", text_color="#ef4444")


if __name__ == "__main__":
    app = BlindOracleApp()
    app.mainloop()