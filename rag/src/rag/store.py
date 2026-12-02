import hashlib
from pathlib import Path
 
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
 
from .config import Configuration
 
 
class KnowledgeBase:
    def __init__(self, configuration: Configuration) -> None:
        self.__configuration: Configuration = configuration
        self.__configuration.chroma_directory.mkdir(parents=True, exist_ok=True)
        self.__embeddings: OllamaEmbeddings = OllamaEmbeddings(
            model=self.__configuration.embed_model,
            base_url=self.__configuration.ollama_url,
        )
        self.__vector_database: Chroma = Chroma(
            collection_name=self.__configuration.collection_name,
            embedding_function=self.__embeddings,
            persist_directory=str(self.__configuration.chroma_directory),
        )
        self.__splitter: RecursiveCharacterTextSplitter = (
            RecursiveCharacterTextSplitter(
                chunk_size=self.__configuration.chunk_size,
                chunk_overlap=self.__configuration.chunk_overlap,
            )
        )
 
    @staticmethod
    def __compute_file_hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
 
    @staticmethod
    def __load_file(path: Path):
        loader = None
        extension: str = path.suffix.lower()
        if extension == ".pdf":
            loader = PyPDFLoader(str(path)).load()
        elif extension in [".txt", ".md"]:
            loader = TextLoader(
                str(path), encoding="utf-8", autodetect_encoding=True
            ).load()
        else:
            raise ValueError(
                f"Unsupported format exception. Found: {extension}, Expected: [.pdf, .txt, .md]"
            )
        return loader
 
    def add_file(self, file_path: Path) -> tuple[str, int]:
        if file_path.suffix.lower() not in self.__configuration.supported_extensions:
            raise ValueError(
                f"Unsupported format exception. Found: {file_path.suffix}, Expected: {self.__configuration.supported_extensions}"
            )
 
        document_id: str = self.__compute_file_hash(file_path)
        self.delete_document(document_id)
 
        pages = self.__load_file(file_path)
        chunks = self.__splitter.split_documents(pages)
 
        if not chunks:
            raise ValueError("No data in file")
 
        for index, chunk in enumerate(chunks):
            chunk.metadata = {
                "doc_id": document_id,
                "name": file_path.name,
                "page": chunk.metadata.get("page", 0),
            }
 
        ids = [f"{document_id}:{i}" for i in range(len(chunks))]
 
        self.__vector_database.add_documents(chunks, ids=ids)
        return document_id, len(chunks)
 
    def list_documents(self) -> dict[str, dict]:
        data = self.__vector_database.get(include=["metadatas"])
        documents: dict[str, dict] = {}
        for metadata in data["metadatas"]:
            entry = documents.setdefault(
                metadata["doc_id"],
                {
                    "name": metadata["name"],
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return documents
 
    def delete_document(self, document_id: str) -> int:
        ids = self.__vector_database.get(where={"doc_id": document_id})["ids"]
        if ids:
            self.__vector_database.delete(ids=ids)
        return len(ids)
 
    def search(self, question: str, k: int | None = None):
        return self.__vector_database.similarity_search(
            question, k=k or self.__configuration.top_k
        )