import os
import threading
import customtkinter as ctk
from tkinter import filedialog, messagebox
from indexer_module import DocumentIndexer
from inference_module import RAGInferenceEngine

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class BlindOracleUI(ctk.CTk):
    def __init__(self, indexer: DocumentIndexer, engine: RAGInferenceEngine):
        super().__init__()
        self.indexer = indexer
        self.engine = engine
        self.document_ready = False

        self.title("Blind Oracle - Offline Privacy-First RAG")
        self.geometry("900x700")
        self.minsize(750, 550)
        self._build_layout()

    def _build_layout(self):
        header = ctk.CTkFrame(self, corner_radius=0, height=60)
        header.pack(fill="x", padx=0, pady=0)

        title = ctk.CTkLabel(header, text="🔮 Blind Oracle", font=ctk.CTkFont(size=20, weight="bold"))
        title.pack(side="left", padx=20, pady=15)

        subtitle = ctk.CTkLabel(header, text="Local & Air-Gapped Document Intelligence", font=ctk.CTkFont(size=12), text_color="gray70")
        subtitle.pack(side="left", padx=5, pady=15)

        file_bar = ctk.CTkFrame(self)
        file_bar.pack(fill="x", padx=20, pady=(15, 10))

        self.upload_btn = ctk.CTkButton(file_bar, text="Choose Document (PDF/DOCX)", command=self._select_and_index_file)
        self.upload_btn.pack(side="left", padx=10, pady=10)

        self.file_label = ctk.CTkLabel(file_bar, text="No document indexed yet", text_color="gray60", anchor="w")
        self.file_label.pack(side="left", fill="x", expand=True, padx=10, pady=10)

        self.chat_display = ctk.CTkTextbox(self, wrap="word", font=ctk.CTkFont(size=14), corner_radius=8)
        self.chat_display.pack(fill="both", expand=True, padx=20, pady=5)
        self.chat_display.insert("end", "System: Welcome to Blind Oracle. Please upload a PDF or DOCX file to get started.\n\n")
        self.chat_display.configure(state="disabled")

        input_bar = ctk.CTkFrame(self)
        input_bar.pack(fill="x", padx=20, pady=10)

        self.query_entry = ctk.CTkEntry(
            input_bar,
            placeholder_text="Upload a document first...",
            font=ctk.CTkFont(size=13),
            height=40,
            state="disabled"
        )
        self.query_entry.pack(side="left", fill="x", expand=True, padx=(10, 10), pady=10)
        self.query_entry.bind("<Return>", lambda event: self._start_inference())

        self.send_btn = ctk.CTkButton(
            input_bar,
            text="Ask",
            width=90,
            height=40,
            command=self._start_inference,
            state="disabled"
        )
        self.send_btn.pack(side="right", padx=(0, 10), pady=10)

        self.status_bar = ctk.CTkLabel(self, text="Ready. Please select a document.", text_color="gray60", anchor="w", font=ctk.CTkFont(size=11))
        self.status_bar.pack(fill="x", padx=25, pady=(0, 8))

    def _append_chat(self, speaker: str, message: str):
        self.chat_display.configure(state="normal")
        self.chat_display.insert("end", f"{speaker}:\n{message}\n\n")
        self.chat_display.see("end")
        self.chat_display.configure(state="disabled")

    def _select_and_index_file(self):
        file_path = filedialog.askopenfilename(
            title="Select Document",
            filetypes=[("Documents", "*.pdf;*.docx"), ("PDF Files", "*.pdf"), ("DOCX Files", "*.docx")]
        )
        if not file_path:
            return

        self.upload_btn.configure(state="disabled")
        self.query_entry.configure(state="disabled")
        self.send_btn.configure(state="disabled")
        self.status_bar.configure(text=f"Indexing '{os.path.basename(file_path)}'... Please wait.")

        threading.Thread(target=self._worker_index, args=(file_path,), daemon=True).start()

    def _worker_index(self, file_path: str):
        try:
            total_chunks = self.indexer.index_document(file_path)
            self.document_ready = True
            file_name = os.path.basename(file_path)

            self.after(0, lambda: [
                self.file_label.configure(text=f"Loaded: {file_name} ({total_chunks} chunks indexed)"),
                self.status_bar.configure(text=f"Ready. Document '{file_name}' loaded successfully."),
                self.upload_btn.configure(state="normal"),
                self.query_entry.configure(state="normal", placeholder_text="Ask a question about your document..."),
                self.send_btn.configure(state="normal"),
                self._append_chat("System", f"Document '{file_name}' processed and indexed into {total_chunks} vectors."),
                self.query_entry.focus()
            ])
        except Exception as e:
            self.after(0, lambda: [
                self.status_bar.configure(text="Indexing failed."),
                self.upload_btn.configure(state="normal"),
                messagebox.showerror("Indexing Error", str(e))
            ])

    def _start_inference(self):
        if not self.document_ready:
            messagebox.showwarning("No Document", "Please upload a document first.")
            return

        question = self.query_entry.get().strip()
        if not question:
            return

        self.query_entry.delete(0, "end")
        self._append_chat("You", question)

        self.send_btn.configure(state="disabled")
        self.query_entry.configure(state="disabled")
        self.status_bar.configure(text="Searching ChromaDB and generating answer with Llama 3...")

        threading.Thread(target=self._worker_inference, args=(question,), daemon=True).start()

    def _worker_inference(self, question: str):
        try:
            result = self.engine.ask(question)
            answer = result["answer"]
            sources = result.get("sources", [])

            response_text = answer
            if sources:
                response_text += "\n\n📄 Sources Retrieved (k=3):"
                for i, doc in enumerate(sources, 1):
                    preview = doc.page_content.replace("\n", " ")[:120]
                    page = doc.metadata.get("page", "N/A")
                    response_text += f"\n  [{i}] (Page {page}): \"{preview}...\""

            self.after(0, lambda: [
                self._append_chat("Blind Oracle", response_text),
                self.status_bar.configure(text="Ready"),
                self.send_btn.configure(state="normal"),
                self.query_entry.configure(state="normal"),
                self.query_entry.focus()
            ])
        except Exception as e:
            self.after(0, lambda: [
                self._append_chat("Error", f"Failed: {str(e)}"),
                self.status_bar.configure(text="Inference failed."),
                self.send_btn.configure(state="normal"),
                self.query_entry.configure(state="normal")
            ])