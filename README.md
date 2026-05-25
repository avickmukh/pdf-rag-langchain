# PDF Q&A RAG Agent with LangChain

This project is a learning-based implementation of a **PDF Q&A RAG Agent** using **LangChain**.

The app allows a user to ask questions about a PDF document. The system searches inside the PDF, retrieves relevant chunks, and uses an LLM to generate an answer based only on the PDF context.

---

## 1. What We Are Building

```text
PDF Q&A RAG Agent

User provides a PDF.
User asks a question.
Agent searches inside the PDF.
Agent retrieves relevant content.
LLM answers using only that PDF context.
```

---

## 2. Main Flow Diagram

```mermaid
flowchart TD
    A[User] --> B[Ask Question]

    B --> C[LangChain Agent]

    C --> D{Does question need PDF search?}

    D -->|Yes| E[PDF Search Tool]
    D -->|No| F[Direct Response / Clarification]

    E --> G[Retriever]
    G --> H[FAISS Vector Database]
    H --> I[Relevant PDF Chunks]

    I --> J[LLM]
    B --> J

    J --> K[Final Answer with Source Pages]
    K --> A
```

---

## 3. Full Component-Wise Architecture

```mermaid
flowchart LR
    subgraph Input["Input Layer"]
        A1[PDF File]
        A2[User Question]
    end

    subgraph Indexing["Indexing Pipeline - Before Asking Questions"]
        B1[PDF Loader]
        B2[Text Extractor]
        B3[Text Splitter]
        B4[Chunks]
        B5[Embedding Model]
        B6[Vector Store - FAISS]
    end

    subgraph Agent["Agent Runtime - During Question Answering"]
        C1[LangChain Agent]
        C2[PDF Search Tool]
        C3[Retriever]
        C4[Retrieved Context]
        C5[LLM]
        C6[Final Answer]
    end

    A1 --> B1
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> B5
    B5 --> B6

    A2 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> B6
    B6 --> C4
    C4 --> C5
    A2 --> C5
    C5 --> C6
```

---

## 4. Two Big Phases We Are Learning

The project has two main phases:

1. **Indexing Phase**
2. **Question Answering Phase**

---

## 5. Phase 1: Indexing Pipeline

This happens **before the user asks questions**.

```mermaid
flowchart TD
    A[PDF File] --> B[Load PDF using PyPDFLoader]
    B --> C[Extract Text Page by Page]
    C --> D[Split Text into Chunks]
    D --> E[Create Embeddings]
    E --> F[Store Embeddings in FAISS Vector DB]
```

### Concepts Learned in Indexing Phase

| Step                    | Concept          | Tool                             |
| ----------------------- | ---------------- | -------------------------------- |
| Load PDF                | Document loading | `PyPDFLoader`                    |
| Extract text            | PDF parsing      | `pypdf`                          |
| Split text              | Chunking         | `RecursiveCharacterTextSplitter` |
| Convert text to vectors | Embeddings       | `OpenAIEmbeddings`               |
| Store vectors           | Vector database  | `FAISS`                          |

---

## 6. Phase 2: Question Answering Pipeline

This happens **when the user asks a question**.

```mermaid
flowchart TD
    A[User Question] --> B[LangChain Agent]
    B --> C[Agent decides to use PDF Search Tool]
    C --> D[Convert Question into Embedding]
    D --> E[Search FAISS Vector DB]
    E --> F[Retrieve Top Matching Chunks]
    F --> G[Send Question + Chunks to LLM]
    G --> H[Generate Final Answer]
    H --> I[Show Answer + Source Pages]
```

### Concepts Learned in Question Answering Phase

| Step                 | Concept         | Tool                 |
| -------------------- | --------------- | -------------------- |
| User asks question   | Input handling  | Python CLI           |
| Agent decides action | Agent reasoning | LangChain Agent      |
| Search PDF           | Tool calling    | `@tool`              |
| Find relevant chunks | Semantic search | FAISS retriever      |
| Generate answer      | LLM response    | `ChatOpenAI`         |
| Show source          | Explainability  | Metadata page number |

---

## 7. Component-by-Component Diagram

```mermaid
flowchart TB
    A[PDF File] --> B[PyPDFLoader]

    B --> C[LangChain Document Objects]

    C --> D[RecursiveCharacterTextSplitter]

    D --> E[Text Chunks]

    E --> F[OpenAI Embedding Model]

    F --> G[Vector Embeddings]

    G --> H[FAISS Vector Store]

    I[User Question] --> J[LangChain Agent]

    J --> K[search_pdf Tool]

    K --> L[Similarity Search]

    L --> H

    H --> M[Top Relevant Chunks]

    M --> N[Prompt Context]

    I --> N

    N --> O[ChatOpenAI LLM]

    O --> P[Answer with Page Sources]
```

---

## 8. Normal RAG vs Agentic RAG

### Normal RAG

```mermaid
flowchart LR
    A[Question] --> B[Retriever]
    B --> C[Relevant Chunks]
    C --> D[LLM]
    D --> E[Answer]
```

In **normal RAG**, retrieval happens every time.

### Agentic RAG

```mermaid
flowchart LR
    A[Question] --> B[Agent]
    B --> C{Need PDF Search?}
    C -->|Yes| D[Use search_pdf Tool]
    C -->|No| E[Answer / Ask Clarification]
    D --> F[Retriever]
    F --> G[Relevant Chunks]
    G --> H[LLM]
    H --> I[Final Answer]
```

In **agentic RAG**, the agent decides whether to use a tool.

---

## 9. Code to Concept Mapping

| Code Part                        | Meaning                             |
| -------------------------------- | ----------------------------------- |
| `PyPDFLoader`                    | Reads PDF                           |
| `RecursiveCharacterTextSplitter` | Splits PDF text into smaller chunks |
| `OpenAIEmbeddings`               | Converts chunks into vectors        |
| `FAISS.from_documents()`         | Stores vectors locally              |
| `@tool search_pdf()`             | Makes PDF search available to agent |
| `create_agent()`                 | Creates LangChain agent             |
| `ChatOpenAI()`                   | LLM that answers                    |
| `agent.invoke()`                 | Runs the agent for each question    |

---

## 10. Mental Model

```text
PDF = Knowledge Source

Chunking = Breaking the book into small paragraphs

Embedding = Giving each paragraph a meaning-based number

Vector DB = Smart library index

Retriever = Librarian who finds relevant paragraphs

Agent = Manager who decides which tool to use

LLM = Writer who creates the final answer

Source Page = Proof of where the answer came from
```

---

## 11. Tech Stack

| Area            | Tool                           |
| --------------- | ------------------------------ |
| Language        | Python                         |
| Framework       | LangChain                      |
| PDF Loader      | PyPDFLoader                    |
| Text Splitter   | RecursiveCharacterTextSplitter |
| Embeddings      | OpenAIEmbeddings               |
| Vector Database | FAISS                          |
| LLM             | ChatOpenAI                     |
| Agent           | LangChain Agent                |
| Interface       | CLI                            |

---

## 12. Project Folder Structure

```text
pdf-rag-langchain/
│
├── app.py
├── .env
├── README.md
├── data/
│   └── sample.pdf
└── venv/
```

---

## 13. Installation

Install required packages:

```bash
pip install -U langchain langchain-openai langchain-community langchain-text-splitters pypdf faiss-cpu python-dotenv
```

---

## 14. Windows Virtual Environment Setup

Create virtual environment:

```powershell
python -m venv venv
```

Activate virtual environment in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation and shows a script execution error, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```powershell
.\venv\Scripts\Activate.ps1
```

After activation, you should see something like:

```powershell
(venv) PS C:\your\project\path\pdf-rag-langchain>
```

---

## 15. Windows Command Prompt Activation

If you are using normal Command Prompt instead of PowerShell:

```cmd
venv\Scripts\activate.bat
```

---

## 16. Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

---

## 17. Add Your PDF

Create a `data` folder:

```powershell
mkdir data
```

Add your PDF file as:

```text
data/sample.pdf
```

Important: make sure the file is a real PDF.

A valid PDF should start with:

```text
%PDF
```

If the file starts with:

```text
PK
```

then it is likely a `.docx`, `.pptx`, `.xlsx`, or zip-based file renamed as `.pdf`.

---

## 18. Run the App

```powershell
python app.py
```

Example questions:

```text
What is this PDF about?
Summarize the key points.
Which page talks about pricing?
What are the risks mentioned in the document?
```

---

## 19. Current Agent App Code

Create `app.py` with the following code:

```python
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
```

---

## 20. What Each Important Code Block Does

### `load_dotenv()`

Loads environment variables from `.env`.

Used for:

```env
OPENAI_API_KEY=your_api_key_here
```

---

### `validate_pdf()`

Checks whether the file is actually a PDF.

This prevents errors like:

```text
invalid pdf header: b'PK'
EOF marker not found
```

---

### `PyPDFLoader`

Reads the PDF and converts it into LangChain `Document` objects.

Each document has:

```text
page_content
metadata
```

---

### `RecursiveCharacterTextSplitter`

Splits long PDF text into smaller chunks.

Example:

```python
chunk_size=1000
chunk_overlap=200
```

Meaning:

| Setting             | Meaning                              |
| ------------------- | ------------------------------------ |
| `chunk_size=1000`   | Each chunk is around 1000 characters |
| `chunk_overlap=200` | 200 characters repeat between chunks |

Overlap protects context when a paragraph is cut between two chunks.

---

### `OpenAIEmbeddings`

Converts text chunks into vector embeddings.

Example:

```text
"Refund policy is 30 days"
```

becomes a numerical vector like:

```text
[0.012, -0.33, 0.91, ...]
```

This allows semantic search.

---

### `FAISS`

Stores vector embeddings locally.

When the user asks a question, FAISS finds chunks that are semantically similar to the question.

---

### `@tool search_pdf()`

Converts a normal Python function into a LangChain tool.

The agent can call this tool when it needs to search the PDF.

---

### `create_agent()`

Creates the LangChain agent using:

```text
LLM + tools + system prompt
```

---

### `agent.invoke()`

Runs the agent for each user question.

---

## 21. Learning Roadmap from This Project

```mermaid
mindmap
  root((PDF Q&A RAG Agent))
    Python Basics
      Functions
      Loops
      File paths
      Virtual environment
      Environment variables
    LangChain Basics
      Documents
      Loaders
      Text Splitters
      Chains
      Tools
      Agents
    RAG Concepts
      Indexing
      Chunking
      Embeddings
      Vector Store
      Retrieval
      Generation
    Vector Database
      FAISS
      Similarity Search
      Top K Results
    LLM Concepts
      Prompting
      Context Window
      Temperature
      Hallucination Control
    Agentic AI
      Tool Calling
      Agent Decision
      Search Tool
      Multi-step Reasoning
    Production Concepts
      Source Citation
      Error Handling
      Persist Vector DB
      Streamlit UI
      Multi PDF Support
```

---

## 22. Next Improvements

After this basic CLI version, the project can be improved step by step.

### Improvement 1: Persist FAISS Vector Database

Currently, every time we run the app, it loads the PDF, splits text, creates embeddings, and creates a new FAISS index.

Better version:

```text
First run:
PDF → chunks → embeddings → save FAISS index

Next run:
Load saved FAISS index directly
```

Benefit:

- Faster startup
- Lower embedding cost
- Better for large PDFs

---

### Improvement 2: Add Streamlit UI

Current app is CLI based.

We can add a web UI using Streamlit:

```text
Upload PDF
Ask question
View answer
View source pages
```

---

### Improvement 3: Multi-PDF Support

Instead of one PDF:

```text
data/sample.pdf
```

Support multiple PDFs:

```text
data/
  policy.pdf
  product-guide.pdf
  pricing.pdf
```

Then the retriever can search across all PDFs.

---

### Improvement 4: Add More Agent Tools

Current tool:

```text
search_pdf
```

Future tools:

| Tool                   | Purpose                      |
| ---------------------- | ---------------------------- |
| `search_pdf`           | Search inside PDF            |
| `summarize_pdf`        | Summarize full PDF           |
| `list_pdf_pages`       | Show page-level overview     |
| `compare_pdf_sections` | Compare two parts of the PDF |
| `save_answer_to_file`  | Save response locally        |

---

### Improvement 5: Better Source Citations

Current source output:

```text
Page: 2
```

Better output:

```text
Answer:
The refund period is 30 days.

Sources:
- Page 2, paragraph 3
- Page 4, policy section
```

---

### Improvement 6: Add Conversation Memory

Current app treats every question independently.

With memory:

```text
User: What is the refund policy?
Assistant: It is 30 days.

User: Is there any exception?
Assistant: Yes, based on the same refund policy section...
```

---

### Improvement 7: Production-Style Backend

Future architecture:

```text
Frontend UI
    ↓
Backend API
    ↓
PDF Processor
    ↓
Vector Database
    ↓
LangChain Agent
    ↓
LLM
    ↓
Answer with Sources
```

---

## 23. Final Goal

The goal of this project is not just to build a PDF chatbot.

The real goal is to learn the full foundation of modern AI applications:

```text
Documents
    ↓
Chunking
    ↓
Embeddings
    ↓
Vector Search
    ↓
Retrieval
    ↓
LLM Answering
    ↓
Tool Calling
    ↓
Agentic AI
```

This same pattern is used in many real-world AI systems:

- Internal company knowledge base
- Legal document assistant
- HR policy assistant
- Product documentation chatbot
- Customer support assistant
- Research paper assistant
- Compliance document Q&A
- Enterprise search assistant

---

## 24. Summary

This project teaches:

| Area                | What You Learn                                                  |
| ------------------- | --------------------------------------------------------------- |
| Python              | Functions, loops, file handling, environment variables          |
| LangChain           | Loaders, splitters, tools, agents                               |
| RAG                 | Indexing, retrieval, generation                                 |
| Embeddings          | Text to vector conversion                                       |
| Vector DB           | Similarity search using FAISS                                   |
| LLM                 | Answer generation using context                                 |
| Agentic AI          | Tool calling and decision-based retrieval                       |
| Production Thinking | Source citation, validation, persistence, UI, multi-PDF support |

---

## 25. Final Mental Picture

```text
PDF Q&A RAG Agent

PDF becomes searchable knowledge.
Embeddings create a smart index.
Retriever finds relevant context.
Agent decides when to search.
LLM writes the final answer.
Sources make the answer trustworthy.
```
