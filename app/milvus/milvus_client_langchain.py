"""
Simplified Milvus client implementation using Langchain's recommended approach
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from pymilvus import connections, utility

from app.utils.embedding_factory import TypeCollectionRegistry
from app.utils.logger_util import get_logger

logger = get_logger(__name__)


class LangchainMilvusClient:
    """
    Handles all interactions with a Milvus collection for a given document type.
    Responsible for initializing the Milvus connection, managing embeddings, and adding documents.
    """

    def __init__(self, doc_type: str, milvus_url: str) -> None:
        """
        Initialize a Milvus client for a specific document type.
        Args:
            doc_type (str): Document type (e.g., 'docs', 'images').
            milvus_url (str): Milvus server URL.
        Sets up embedding model, embedding function, collection name, and Milvus client instance.
        """
        embedding_model = TypeCollectionRegistry.get_model_for_doc_type(doc_type)
        embedding_function = HuggingFaceEmbeddings(model_name=embedding_model)
        collection_name = TypeCollectionRegistry.get_collection_for_type(doc_type)
        self.embedding_model = embedding_model
        self.embedding_function = embedding_function
        self.collection_name = collection_name
        self.milvus_url = milvus_url
        host_port = self.milvus_url.replace("http://", "").replace("https://", "")
        try:
            host, port = host_port.split(":")
        except ValueError:
            host = host_port
            port = "19530"
        self.client = Milvus(
            collection_name=self.collection_name,
            embedding_function=embedding_function,
            connection_args={"host": host, "port": port},
            auto_id=True,
            primary_field="pk",
            text_field="text",
            vector_field="vector",
        )
        logger.info(f"Successfully initialized Milvus client for {collection_name}")

    def add_documents(self, documents) -> list:
        """
        Add a list of documents to the Milvus collection.
        Args:
            documents (list): List of document objects to add.
        Returns:
            List of IDs of the inserted documents.
        """
        return self.client.add_documents(documents)

    def similarity_search(self, query, k: int = 5) -> list:
        """
        Search for documents similar to the query.
        Args:
            query (str): Query string.
            k (int): Number of results to return (default: 5).
        Returns:
            List of similar documents.
        """
        return self.client.similarity_search(query, k=k)

    @staticmethod
    def has_collection(collection_name: str, milvus_url: str) -> bool:
        """
        Check if a collection exists in Milvus.
        Args:
            collection_name (str): Name of the collection.
            milvus_url (str): Milvus server URL.
        Returns:
            bool: True if exists, False otherwise.
        """
        try:
            host_port = milvus_url.replace("http://", "").replace("https://", "")
            try:
                host, port = host_port.split(":")
            except ValueError:
                host = host_port
                port = "19530"
            connections.connect("default", host=host, port=port)
            return utility.has_collection(collection_name)
        except Exception as e:
            logger.error(f"Error checking collection existence: {e}")
            return False

    @staticmethod
    def delete_collection(collection_name: str, milvus_url: str) -> None:
        """
        Delete a Milvus collection by name.
        Args:
            collection_name (str): Name of the collection to delete.
            milvus_url (str): Milvus server URL.
        """
        try:
            host_port = milvus_url.replace("http://", "").replace("https://", "")
            try:
                host, port = host_port.split(":")
            except ValueError:
                host = host_port
                port = "19530"
            connections.connect("default", host=host, port=port)
            utility.drop_collection(collection_name)
            logger.info(f"Collection '{collection_name}' deleted from Milvus")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")


class MilvusClientFactory:
    """
    Factory for managing and reusing Milvus client instances by document type.
    Ensures only one client per doc_type exists at a time.
    """

    _clients = {}

    @staticmethod
    def get_client(doc_type: str, milvus_url: str) -> "LangchainMilvusClient":
        """
        Get or create a Milvus client for a given doc_type.
        Args:
            doc_type (str): Document type.
            milvus_url (str): Milvus server URL.
        Returns:
            LangchainMilvusClient instance.
        """
        key = doc_type
        if key not in MilvusClientFactory._clients:
            MilvusClientFactory._clients[key] = LangchainMilvusClient(
                doc_type, milvus_url
            )
        return MilvusClientFactory._clients[key]

    @staticmethod
    def delete_client(doc_type: str) -> None:
        """
        Delete a Milvus client instance for a given doc_type.
        Args:
            doc_type (str): Document type.
        """
        key = doc_type
        if key in MilvusClientFactory._clients:
            del MilvusClientFactory._clients[key]

    @staticmethod
    def has_client(doc_type: str) -> bool:
        """
        Check if a Milvus client instance exists for a doc_type.
        Args:
            doc_type (str): Document type.
        Returns:
            bool: True if exists, False otherwise.
        """
        return doc_type in MilvusClientFactory._clients

    @staticmethod
    def get_all_clients() -> dict:
        """
        Get all currently cached Milvus client instances.
        Returns:
            dict: Mapping of doc_type to LangchainMilvusClient instances.
        """
        return MilvusClientFactory._clients
