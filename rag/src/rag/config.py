from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Configuration:
    llm_model: str = "gemma3:1b"
    embed_model: str = "nomic-embed-text"
    ollama_url: str = "http://localhost:11434"

    chroma_directory: Path = Path.home() / ".rag" / "chroma"
    collection_name: str = "documents"

    chunk_size: int = 1_000
    chunk_overlap: int = 150
    top_k: int = 4

    supported_extensions: frozenset[str] = frozenset({".txt", ".md", ".pdf"})

    system_prompt: str = (
        "Tu es un assistant qui répond en français. "
        "Tu dois répondre aux questions de l'utilisateur en utilisant uniquement "
        "les informations contenues dans les documents fournis. "
        "Si tu ne trouves pas la réponse dans les documents, réponds 'Je ne sais pas'."
    )


@lru_cache(maxsize=1)
def get_configuration() -> Configuration:
    return Configuration()