import os
import pickle
import hashlib

CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', 'Data', 'report_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

def get_cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f'{key}.pkl')

def load_report_from_cache(snapshot: dict) -> tuple:
    snap_hash = hashlib.md5(str(snapshot).encode()).hexdigest()
    path = get_cache_path(snap_hash)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None

def save_report_to_cache(snapshot: dict, report, narrative):
    snap_hash = hashlib.md5(str(snapshot).encode()).hexdigest()
    path = get_cache_path(snap_hash)
    # Salva apenas strings (relatório e narrativa)
    report_text = getattr(report, 'summary', str(report))
    narrative_text = str(narrative)
    with open(path, 'wb') as f:
        pickle.dump((report_text, narrative_text), f)
