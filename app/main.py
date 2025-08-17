import os
import sys
import PyPDF2
import time
from pypdf.errors import PdfStreamError, PdfReadError
from app.ingestion.processed_tracker import ProcessedFileTracker
from app.ingestion import start_watching
from langchain_community.document_loaders import PDFMinerLoader
from app.milvus.milvus_utils_langchain import upload_file_in_milvus
from app.utils.embedding_factory import TypeCollectionRegistry
from langchain_huggingface import HuggingFaceEmbeddings


# Add the project root to Python path to resolve imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)



def is_valid_pdf(file_path):
    try:
        with open(file_path, 'rb') as f:
            PyPDF2.PdfReader(f)
        return True
    except Exception as e:
        print(f"PDF validation error: {e}")
        return False

def main():
    # Resolve the absolute path to the data directory
    current_dir = os.path.dirname(__file__)
    data_dir = os.path.abspath(os.path.join(current_dir, "../data"))
    tracker_path = os.path.join(data_dir, "processed.txt")
    tracker = ProcessedFileTracker(tracker_path)

    def my_callback(file_path):
        # Skip files that have already been processed
        if tracker.is_processed(file_path):
            print(f"Skipping already processed file: {file_path}")
            return
            
        if file_path.lower().endswith('.pdf'):
            if not is_valid_pdf(file_path):
                print(f"Skipping invalid PDF: {file_path}")
                tracker.mark_processed(file_path)  # Mark invalid PDFs as processed to avoid retrying
                return
            
            try:
                print(f"Processing PDF: {file_path}")
                start_time = time.time()

                
                # Step 2: Update in Milvus
                print("  - Updating Milvus (this may take some time)...")
                update_start = time.time()
                upload_file_in_milvus(file_path)

                update_time = time.time() - update_start
                print(f"  - Milvus updated in {update_time:.2f} seconds")
                
                # Mark as processed AFTER successful processing
                print(f"Successfully processed file: {file_path}")
                tracker.mark_processed(file_path)
                print(f"Marked as processed: {file_path}")
                
                total_time = time.time() - start_time
                print(f"Total processing time: {total_time:.2f} seconds")
                
            except (PdfStreamError, PdfReadError, Exception) as e:
                print(f"Error processing PDF {file_path}: {e}")
                # Mark as processed to prevent repeated attempts that will fail
                tracker.mark_processed(file_path)
                print(f"Marked as processed despite error: {file_path}")
        else:
            # Handle non-PDF files here
            print(f"Processing non-PDF file: {file_path}")
            # TODO: Add your non-PDF file processing logic here
            tracker.mark_processed(file_path)
            print(f"Marked as processed: {file_path}")

    # One-time scan of existing files
    try:
        print("Scanning existing files in data directory...")
        current_files = set()
        total_files = len([f for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))])
        processed_count = 0
        
        for fname in os.listdir(data_dir):
            fpath = os.path.join(data_dir, fname)
            if os.path.isfile(fpath):
                processed_count += 1
                print(f"Processing file {processed_count}/{total_files}: {fname}")
                my_callback(fpath)
                current_files.add(fpath)
                
        # Remove processed entries for deleted files
        processed_files = set(tracker._processed)
        deleted_files = processed_files - current_files
        for f in deleted_files:
            tracker.unmark_processed(f)
            print(f"Removed from processed list (file no longer exists): {f}")
            
        print(f"Finished processing {processed_count} files")
    except FileNotFoundError:
        print(f"Error: Data directory not found: {data_dir}")
        return

    # Start watching for new changes
    print(f"Watching for changes in: {data_dir}")
    start_watching(data_dir, my_callback)

if __name__ == "__main__":
    main()