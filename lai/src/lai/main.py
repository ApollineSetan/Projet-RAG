from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

SYSTEM_PROMPT = (
    "Tu es un assistant expert. Tu vas répondre aux questions de l'utilisateur "
    "et si tu n'as pas la réponse, tu n'inventes rien et dis que tu ne sais pas."
)


def main() -> None:
    llm = ChatOllama(model="gemma3:1b")

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = prompt | llm

    response = chain.invoke({"question": "Présente-toi."})
    print(response.content)


if __name__ == "__main__":
    main()