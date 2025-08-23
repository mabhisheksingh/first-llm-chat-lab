"""
Simplified Milvus utilities using Langchain
"""

import os
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import PDFMinerLoader

from app.utils.embedding_factory import TypeCollectionRegistry
from app.utils.logger_util import get_logger

from .milvus_client_langchain import LangchainMilvusClient, MilvusClientFactory

# Load environment variables
load_dotenv()

# Get Milvus URL from environment
milvus_url = os.getenv("MILVUS_URL", "http://localhost:19530")

# Collection instance cache
COLLECTION_NAME_INSTANCE_MAP = {}

# Type hint for collection types
CollectionType = Literal["docs"]

logger = get_logger(__name__)


def get_collection_instance_by_doc_type(doc_type: str) -> LangchainMilvusClient:
    """
    Get the collection instance for a given doc type.
    Args:
        doc_type (str): Document type.
    Returns:
        LangchainMilvusClient: Collection instance for the doc type.
    """
    collection_name = TypeCollectionRegistry.get_collection_for_type(doc_type)
    if collection_name not in COLLECTION_NAME_INSTANCE_MAP:
        COLLECTION_NAME_INSTANCE_MAP[collection_name] = MilvusClientFactory.get_client(
            doc_type, milvus_url
        )
    logger.info(f"All prepared collections: {COLLECTION_NAME_INSTANCE_MAP}")
    return COLLECTION_NAME_INSTANCE_MAP[collection_name]


def get_collection(file_path: str) -> Optional[str]:
    """
    Get the collection name for a file.
    Args:
        file_path (str): Path to the file.
    Returns:
        Optional[str]: Collection name or None if unknown.
    """
    doc_type = TypeCollectionRegistry.get_doc_type_from_path(file_path)
    return TypeCollectionRegistry.get_collection_for_type(doc_type)


def ingest_pdf_to_milvus(pdf_path: str) -> None:
    """
    Ingest a PDF file into the appropriate Milvus collection.
    Args:
        pdf_path (str): Path to the PDF file.
    Returns:
        None
    Raises:
        Exception: If ingestion fails.
    """
    try:
        # Use PDFMinerLoader as per user's preference
        loader = PDFMinerLoader(pdf_path)
        documents = loader.load()
        doc_type = TypeCollectionRegistry.get_doc_type_from_path(pdf_path)
        logger.info(f"Detected doc type: {doc_type}")

        # Ensure consistent metadata for all documents
        for doc in documents:
            # Add file path to metadata if not present
            if "source" not in doc.metadata:
                doc.metadata["source"] = pdf_path

            # Add page info if not present
            if "page" not in doc.metadata:
                doc.metadata["page"] = 0

            # Ensure all expected fields are present with default values
            doc.metadata["chunk_id"] = doc.metadata.get("chunk_id", 0)
            doc.metadata["chunk"] = doc.metadata.get("chunk", 0)

        # Get the appropriate Milvus client
        milvus_client = get_collection_instance_by_doc_type(doc_type)

        # Add documents to Milvus
        logger.info(
            f"Adding {len(documents)} document(s) to Milvus collection {get_collection(pdf_path)}..."
        )
        ids = milvus_client.add_documents(documents)
        logger.info(
            f"Ingested {pdf_path} into Milvus collection {get_collection(pdf_path)}. Generated {len(ids)} IDs."
        )
    except Exception as e:
        logger.error(f"Error ingesting PDF: {e}")
        raise


def delete_collection(collection_name: str) -> None:
    """
    Delete a Milvus collection.
    Args:
        collection_name (str): Name of the collection to delete.
    Returns:
        None
    """
    logger.info(f"Deleting collection {collection_name}")
    LangchainMilvusClient.delete_collection(collection_name, milvus_url)


def upload_file_in_milvus(file_path: str) -> None:
    """
    Update a file in Milvus, creating the collection if it doesn't exist.
    Args:
        file_path (str): Path to the file.
    Returns:
        None
    """
    # Get collection name based on file path
    logger.info("Ingesting file into Milvus...")
    collection_name = get_collection(file_path)
    doc_type = TypeCollectionRegistry.get_doc_type_from_path(file_path)
    if not collection_name:
        logger.warning(f"Unknown file type for {file_path}, skipping Milvus update.")
        return
    # Check if collection exists
    if not LangchainMilvusClient.has_collection(collection_name, milvus_url):
        logger.info(f"Collection {collection_name} does not exist, creating it...")
        MilvusClientFactory.get_client(doc_type, milvus_url)
    # Ingest the document
    logger.info(f"Updating {file_path} in Milvus collection {collection_name}...")
    call_loader_based_on_doc_type(doc_type, file_path)


# This code runs only in python 3.10 or above versions
def call_loader_based_on_doc_type(doc_type: str, file_path: str):
    """
    Call the loader based on the doc type.
    Args:
        doc_type (str): Document type.
        file_path (str): Path to the file.
    Returns:
        None
    """
    logger.info(f"Calling loader based on doc type: {doc_type}")
    match doc_type:
        case "docs":
            return ingest_pdf_to_milvus(file_path)
        case 1:
            return "one"
        case 2:
            return "two"
        case default:
            return "something"
