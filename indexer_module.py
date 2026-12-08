import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")


class DocumentIndexer:
    def __init__(self, db_directory: str = DB_DIR):
        self.db_directory = db_directory
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )

    def extract_and_chunk(self, file_path: str):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported format: {ext}. Only PDF and DOCX files are supported.")

        docs = loader.load()
        if not docs:
            raise ValueError("The uploaded document contains no readable text.")

        return self.text_splitter.split_documents(docs)

    def index_document(self, file_path: str) -> int:
        # Clear previous session vectors so queries only reference the active document
        if os.path.exists(self.db_directory):
            try:
                shutil.rmtree(self.db_directory)
            except Exception:
                pass

        chunks = self.extract_and_chunk(file_path)
        Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.db_directory,
        )
        return len(chunks)

    def get_vector_store(self) -> Chroma:
        return Chroma(
            persist_directory=self.db_directory,
            embedding_function=self.embeddings,
        )