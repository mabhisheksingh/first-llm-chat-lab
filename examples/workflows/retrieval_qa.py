"""
Retrieval-Augmented Generation (RAG) Example Workflow

This script demonstrates how to use LangChain with Ollama and FAISS to answer questions using retrieval from a custom document set.
"""
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain.chains import RetrievalQA
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
ollama_model_name = os.getenv("OLLAMA_MODEL_NAME")
llm = ChatOllama(model=ollama_model_name)

# Example documents (replace with your own)
docs = [
    "LangChain is a framework for building applications with LLMs.",
    "Ollama is used to run language models locally.",
    "FAISS is a library for efficient similarity search."
]

# Build vector store
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_texts(docs, embedding=embeddings)
retriever = vectorstore.as_retriever()

# Create RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm, chain_type="stuff", retriever=retriever
)

# Ask a question
query = "What is LangChain?"
result = qa_chain({"query": query})
print(f"Q: {query}\nA: {result['result']}")
