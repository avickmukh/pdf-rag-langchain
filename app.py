import os
from typing import List

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()


# Global vector store
vector_store = None


def validate_pdf(file_path: str):
    """
    Checks whether the file is really a PDF.
    A valid PDF usually starts with %PDF.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "rb") as f:
        header = f.read(4)

    if header != b"%PDF":
        raise ValueError(
            f"{file_path} is not a valid PDF. "
            f"It starts with {header}, but a valid PDF should start with b'%PDF'."
        )


def load_pdf(file_path: str) -> List[Document]:
    validate_pdf(file_path)

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks: List[Document]):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    store = FAISS.from_documents(chunks, embeddings)
    return store


@tool
def search_pdf(question: str) -> str:
    """
    Search inside the uploaded PDF and return the most relevant text chunks.
    Use this tool whenever the user asks something about the PDF content.
    """
    global vector_store

    if vector_store is None:
        return "PDF vector store is not ready yet."

    results = vector_store.similarity_search(question, k=4)

    if not results:
        return "No relevant content found in the PDF."

    formatted_results = []

    for i, doc in enumerate(results, start=1):
        page = doc.metadata.get("page", "unknown")

        formatted_results.append(
            f"Source {i} | Page: {page}\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted_results)


def create_pdf_agent():
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    )

    system_prompt = """
You are a helpful PDF Q&A agent.

You have access to one tool:
- search_pdf: searches inside the PDF.

Rules:
1. If the user asks anything about the PDF, use the search_pdf tool.
2. Answer only from the retrieved PDF context.
3. If the PDF context does not contain the answer, say:
   "I could not find this information in the PDF."
4. Mention the source page numbers when possible.
5. Do not make up facts.
"""

    agent = create_agent(
        model=llm,
        tools=[search_pdf],
        system_prompt=system_prompt,
    )

    return agent


def extract_final_text(agent_result):
    """
    LangChain agent returns messages.
    This helper extracts the final assistant answer.
    """
    messages = agent_result.get("messages", [])

    if not messages:
        return "No response generated."

    last_message = messages[-1]

    if hasattr(last_message, "content"):
        return last_message.content

    return str(last_message)


def main():
    global vector_store

    pdf_path = "data/sample.pdf"

    print("Loading PDF...")
    documents = load_pdf(pdf_path)
    print(f"Total pages loaded: {len(documents)}")

    print("Splitting PDF into chunks...")
    chunks = split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    print("Creating vector database...")
    vector_store = create_vector_store(chunks)

    print("Creating PDF Agent...")
    agent = create_pdf_agent()

    print("\nPDF Agent is ready.")
    print("Ask questions about your PDF.")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Ask: ")

        if question.lower() == "exit":
            break

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            }
        )

        answer = extract_final_text(result)

        print("\nAnswer:")
        print(answer)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()