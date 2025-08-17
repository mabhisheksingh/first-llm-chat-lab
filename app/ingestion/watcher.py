import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from .processed_tracker import ProcessedFileTracker

class DataFolderWatcher(FileSystemEventHandler):
    """
    Watches a folder for file creation and modification events and triggers a callback.
    Follows SRP: Only handles file system events and delegates processing to the callback.
    """
    def __init__(self, folder_path, callback):
        self.folder_path = folder_path
        self.callback = callback

    def on_created(self, event):
        if not event.is_directory:
            self.callback(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self.callback(event.src_path)

class FolderWatcherService:
    """
    Handles the lifecycle of the Observer.
    Follows SRP: Only manages starting and stopping the observer.
    """
    def __init__(self, folder_path, callback):
        self.event_handler = DataFolderWatcher(folder_path, callback)
        self.observer = Observer()
        self.folder_path = folder_path

    def start(self):
        self.observer.schedule(self.event_handler, self.folder_path, recursive=False)
        self.observer.start()
        print(f"Watching for changes in: {self.folder_path}")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        self.observer.stop()
        self.observer.join()

def start_watching(folder_path, callback):
    """
    Facade function for external use.
    """
    service = FolderWatcherService(folder_path, callback)
    service.start()
