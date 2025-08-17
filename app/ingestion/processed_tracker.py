import os
from threading import Lock

class ProcessedFileTracker:
    def __init__(self, processed_file_path):
        self.processed_file_path = processed_file_path
        self._lock = Lock()
        self._processed = self._load_processed()

    def _load_processed(self):
        if not os.path.exists(self.processed_file_path):
            return set()
        with open(self.processed_file_path, 'r') as f:
            return set(line.strip() for line in f if line.strip())

    def is_processed(self, file_path):
        with self._lock:
            return file_path in self._processed

    def mark_processed(self, file_path):
        with self._lock:
            if file_path not in self._processed:
                with open(self.processed_file_path, 'a') as f:
                    f.write(file_path + '\n')
                self._processed.add(file_path)

    def unmark_processed(self, file_path):
        with self._lock:
            if file_path in self._processed:
                self._processed.remove(file_path)
                # Rewrite the processed file
                with open(self.processed_file_path, 'w') as f:
                    for path in self._processed:
                        f.write(path + '\n')
