"""
QA Client for retrieving information from Milvus vector database and generating responses
"""
from dotenv import load_dotenv
import os
import logging
import sys
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from langchain_milvus import Milvus
from langchain_huggingface import HuggingFaceEmbeddings


from app.milvus.milvus_utils_langchain import get_collection_instance_by_doc_type

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

# Load environment variables from .env if present
load_dotenv()
milvus_url = os.getenv("MILVUS_URL")
model_name = os.getenv("OLLAMA_MODEL_NAME")



if not milvus_url:
    logger.error("MILVUS_URL not set. Please set it in your .env file.")
    sys.exit(1)
if not model_name:
    logger.error("OLLAMA_MODEL_NAME not set. Please set it in your .env file.")
    sys.exit(1)

#Initilize Ollama
try:
    llm = ChatOllama(
        model=model_name,
        temperature=0.1
    )
    logger.info("Ollama initialized successfully.")
except Exception as e:
    logger.error(f"Error initializing Ollama: {e}")
    sys.exit(1)

embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
client = Milvus(
        collection_name="org_documents",
        embedding_function=embedding_function,
        connection_args={"uri": milvus_url},
        index_params={"index_type": "FLAT", "metric_type": "L2"},
        auto_id=True,  # Recommended: set auto_id=True to avoid warning
    )

retrieval_qa = client.as_retriever()
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retrieval_qa, return_source_documents=True)

def main():
    print("\nType your question and press Enter (type 'exit' to quit):")
    while True:
        try:
            user_query = input("\nYour question: ").strip()
            if user_query.lower() in ("exit", "quit"):  # Exit condition
                print("Exiting Q&A. Goodbye!")
                break
            if not user_query:
                print("Please enter a question or type 'exit' to quit.")
                continue
            response = qa.invoke({"query": user_query})
            print(f"\nAnswer: {response['result']}")
            # Optionally show sources:
            # print(f"Sources: {response['source_documents']}")
        except KeyboardInterrupt:
            print("\nExiting Q&A. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()