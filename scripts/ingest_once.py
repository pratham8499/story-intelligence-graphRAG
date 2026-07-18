import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.scripts.ingest_graph_watch import ingest_file, find_files
from backend.core.config import settings

def run_once():
    watch_dir = Path(settings.WATCH_DIR)
    if not watch_dir.exists():
        print(f"Directory {watch_dir} does not exist.")
        return
    
    files = find_files(watch_dir)
    if not files:
        print(f"No files found in {watch_dir}.")
        return

    print(f"Found {len(files)} files to ingest.")
    for file_path in files:
        ingest_file(file_path)

if __name__ == "__main__":
    run_once()
