"""
Simplified Milvus client implementation using Langchain's recommended approach
"""
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from pymilvus import connections, utility

from app.utils.embedding_factory import TypeCollectionRegistry
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

class LangchainMilvusClient:
    def __init__(self, doc_type: str, milvus_url:str):
        """
        Initialize a Milvus client with the specified doc type.
        Args:
            doc_type: doc type (e.g. 'docs', 'images')
            milvus_url: URL for Milvus server
        """
        embedding_model = TypeCollectionRegistry.get_model_for_doc_type(doc_type)
        embedding_function = HuggingFaceEmbeddings(model_name=embedding_model)
        collection_name = TypeCollectionRegistry.get_collection_for_type(doc_type)
        self.embedding_model = embedding_model
        self.embedding_function = embedding_function
        self.collection_name = collection_name
        self.milvus_url = milvus_url
        
        logger.info(f"Initializing Milvus client for collection: {collection_name}")
        
        # Parse host and port from milvus_url
        host_port = self.milvus_url.replace("http://", "").replace("https://", "")
        try:
            host, port = host_port.split(":")
        except ValueError:
            host = host_port
            port = "19530"
        
        # Create Milvus client
        self.client = Milvus(
            collection_name=self.collection_name,
            embedding_function=embedding_function,
            connection_args={"host": host, "port": port},
            auto_id=True,
            primary_field="pk",
            text_field="text",
            vector_field="vector"
        )
        
        logger.info(f"Successfully initialized Milvus client for {collection_name}")

    def add_documents(self, documents):
        """Add documents to the Milvus collection"""
        return self.client.add_documents(documents)
    
    def similarity_search(self, query, k=5):
        """Search for documents similar to the query"""
        return self.client.similarity_search(query, k=k)

    @staticmethod
    def has_collection(collection_name, milvus_url):
        """Check if a collection exists in Milvus"""
        try:
            # Parse host and port from milvus_url
            host_port = milvus_url.replace("http://", "").replace("https://", "")
            try:
                host, port = host_port.split(":")
            except ValueError:
                host = host_port
                port = "19530"
                
            connections.connect("default", host=host, port=port)
            existing_collections = utility.list_collections()
            return collection_name in existing_collections
        except Exception as e:
            logger.error(f"Error checking collections: {e}")
            return False

    @staticmethod
    def create_collection(collection_name: str, milvus_url: str, doc_type:str):
        """Create a new Milvus collection"""
        try:
            # Parse host and port from milvus_url
            host_port = milvus_url.replace("http://", "").replace("https://", "")
            try:
                host, port = host_port.split(":")
            except ValueError:
                host = host_port
                port = "19530"
                
            # Connect to Milvus server
            connections.connect("default", host=host, port=port)
            
            # Check if collection already exists
            if utility.has_collection(collection_name):
                logger.info(f"Collection '{collection_name}' already exists in Milvus")
                return True

            # Get embedding function
            embedding_function_name = TypeCollectionRegistry.get_model_for_doc_type(doc_type)
            embedding_function = HuggingFaceEmbeddings(model=embedding_function_name)
            
            # Milvus doesn't have a create_collection static method,
            # but initializing it will create the collection if it doesn't exist
            LangchainMilvusClient(doc_type, milvus_url)
            
            logger.info(f"Collection '{collection_name}' created in Milvus")
            return True
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            return False

    @staticmethod
    def delete_collection(collection_name, milvus_url):
        """Delete a Milvus collection"""
        try:
            # Parse host and port from milvus_url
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
    """Factory for managing Milvus client instances"""
    _clients = {}

    @staticmethod
    def get_client(doc_type, milvus_url):
        """Get or create a Milvus client instance"""
        key = doc_type
        if key not in MilvusClientFactory._clients:
            MilvusClientFactory._clients[key] = LangchainMilvusClient(
                doc_type, milvus_url
            )
        return MilvusClientFactory._clients[key]

    @staticmethod
    def delete_client(doc_type):
        """Delete a Milvus client instance"""
        key = doc_type
        if key in MilvusClientFactory._clients:
            del MilvusClientFactory._clients[key]

    @staticmethod
    def has_client(doc_type):
        """Check if a Milvus client instance exists"""
        return doc_type in MilvusClientFactory._clients

    @staticmethod
    def get_all_clients():
        return MilvusClientFactory._clients
