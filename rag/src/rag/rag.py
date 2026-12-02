from collections.abc import Iterator
 
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
 
from .config import Configuration, get_configuration
from .store import KnowledgeBase
 
CONFIGURATION: Configuration = get_configuration()
 
PROMPT: ChatPromptTemplate = ChatPromptTemplate(
    messages=[
        ("system", CONFIGURATION.system_prompt),
        ("human", "Contexte: \n{context}\n\nQuestion: {question}"),
    ]
)
 
 
class RagEngine:
    def __init__(self, knownledge: KnowledgeBase) -> None:
        self.__knownledge: KnowledgeBase = knownledge
        self.__llm: ChatOllama = ChatOllama(
            model=CONFIGURATION.llm_model,
            base_url=CONFIGURATION.ollama_url,
            temperature=0.2,
        )
        self.__chain = PROMPT | self.__llm
 
    def ask(self, question: str) -> tuple[Iterator[str], list[str]]:
        documents = self.__knownledge.search(question)
        context = "\n\n---\n\n".join(
            f"[{d.metadata['name']}, p.{d.metadata['page'] + 1}]\n{d.page_content}"
            for d in documents
        )
        sources = sorted(
            {f"{d.metadata['name']} (p.{d.metadata['page'] + 1})" for d in documents}
        )
 
        def stream() -> Iterator[str]:
            if not documents:
                yield "Aucun document indexé : ajoutez-en via le bouton 'Ajouter'."
                return
 
            for chunk in self.__chain.stream(
                {"context": context, "question": question}
            ):
                yield chunk.content
 
        return stream(), sources