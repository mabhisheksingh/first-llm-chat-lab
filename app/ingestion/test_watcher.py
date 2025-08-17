import os
import time
from app.ingestion import start_watching
from app.ingestion.processed_tracker import ProcessedFileTracker

PROCESSED_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/processed.txt'))
tracker = ProcessedFileTracker(PROCESSED_FILE)

def callback_with_tracking(file_path):
    if not tracker.is_processed(file_path):
        print(f"Processing new file: {file_path}")
        # Place your file processing logic here
        tracker.mark_processed(file_path)
    else:
        print(f"Already processed: {file_path}")

def test_callback(file_path):
    print(f"Test callback triggered for: {file_path}")

def test_folder_watcher():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    print(f"Watching data folder: {data_dir}")
    # Start the watcher in a separate thread
    import threading
    watcher_thread = threading.Thread(
        target=start_watching, args=(data_dir, callback_with_tracking), daemon=True
    )
    watcher_thread.start()
    # Wait for the watcher to start
    time.sleep(1)
    # Create a file to trigger the callback
    test_file = os.path.join(data_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("Hello, world!")
    # Wait to ensure the callback is triggered
    time.sleep(2)
    print("Test completed.")
    # Clean up test file
    os.remove(test_file)

if __name__ == "__main__":
    test_folder_watcher()
