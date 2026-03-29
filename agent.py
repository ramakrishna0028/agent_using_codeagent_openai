import os
from dotenv import load_dotenv
from smolagents import CodeAgent, tool, OpenAIServerModel
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_chroma import Chroma

# Load API keys from .env
load_dotenv()

# -------------------------------
# Embeddings for vector store
# -------------------------------
hf = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-small-en",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# -------------------------------
# Chroma vector store
# -------------------------------
vector_store = Chroma(
    persist_directory="./chroma_lagchain_db",
    collection_name="example_collection_3",
    embedding_function=hf
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})  # small k to save tokens

# -------------------------------
# Groq LLM
# -------------------------------
llm = OpenAIServerModel(
    model_id="llama-3.1-8b-instant",  # smaller, current supported model
    api_key=os.getenv("GROQ_API_KEY"),
    api_base="https://api.groq.com/openai/v1"
)

# -------------------------------
# Define your RAG tool
# -------------------------------
@tool
def search_reports(query: str) -> str:
    """
    Search Vodafone Idea annual reports.

    Args:
        query: Financial question about Vodafone Idea.

    Returns:
        Relevant report sections.
    """
    docs = retriever.invoke(query)

    results = []
    for i, doc in enumerate(docs):
        results.append(f"Chunk {i+1}:\n{doc.page_content}")

    return "\n\n".join(results)
# -------------------------------
# Setup agent
# -------------------------------
agent = CodeAgent(
    tools=[search_reports],
    model=llm
)

# -------------------------------
# Run a query
# -------------------------------
response = agent.run("What is Vodafone Idea's revenue in FY24?")
print("==== Agent Response ====")
print(response)