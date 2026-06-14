import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path
import hashlib
from typing import List

# Opcjonalnie wymagane do parsowania PDF
try:
    from PyPDF2 import PdfReader
    HAS_PYPDF2 = True
except Exception:
    HAS_PYPDF2 = False

# Załaduj .env tak jak w rag.py
load_dotenv(dotenv_path=r"E:\SII_agent_02\.env")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ.get("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
)

# Używamy tej samej bazy/chroma co w rag.py
chroma = chromadb.PersistentClient(path="./wiedza")
kolekcja = chroma.get_or_create_collection("procedury", embedding_function=openai_ef)

# Konfiguracja
PROJECT_ROOT = Path(__file__).resolve().parent
DOKUMENTY_DIR = PROJECT_ROOT / "dokumenty"  # zmień jeśli chcesz inny katalog
SUPPORTED_EXTS = {".txt", ".md", ".pdf"}   # rozszerzenia obsługiwane
CHUNK_SIZE = 1000      # liczba znaków na chunk (prosty podział)
CHUNK_OVERLAP = 200    # overlap pomiędzy chunkami


def file_text_from_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    elif ext == ".pdf":
        if not HAS_PYPDF2:
            raise RuntimeError("Brak PyPDF2 — zainstaluj ją aby parsować PDF: pip install PyPDF2")
        text_parts = []
        reader = PdfReader(str(path))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n".join(text_parts)
    else:
        raise RuntimeError(f"Nieobsługiwany format pliku: {ext}")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if c]


def file_version(path: Path) -> int:
    # Prosta "wersja" oparta na mtime (int timestamp). Można zamienić na hash jeśli wolisz.
    return int(path.stat().st_mtime)


def compute_doc_id(path: Path, chunk_index: int) -> str:
    # Unikalne ID per plik/fragment, zachowuje deterministyczność (np. nazwa + hash mtime + index)
    base = f"{path.name}:{file_version(path)}:{chunk_index}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()


def should_index_file(path: Path) -> bool:
    # Możliwość optymalizacji: sprawdź czy istnieją już dokumenty z tym plikiem i tą wersją.
    # Poniżej sprawdzenie po nazwie pliku (z wykorzystaniem metadanych 'zrodlo' i 'wersja').
    # Pobierz wszystkie dokumenty z metadata zrodlo == filename i porównaj wersję.
    try:
        res = kolekcja.query(
            query_texts=["test"],  # nieistotne, po to by użyć filter (starsze chroma może nie wspierać filter)
            n_results=1,
            where={"zrodlo": path.name}
        )
        # jeśli nie ma wyników, res["metadatas"][0] może być []
        metadatas = res.get("metadatas", [[]])
        if not metadatas or len(metadatas[0]) == 0:
            return True
        # jeśli są metadane, sprawdź największą wersję
        versions = [m.get("wersja", 0) for m in metadatas[0]]
        max_version = max(versions) if versions else 0
        return file_version(path) > max_version
    except Exception:
        # Jeśli kolekcja / query nie wspiera where lub coś się wysypie, indeksuj zawsze.
        return True


def index_directory(directory: Path = DOKUMENTY_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    if not files:
        print(f"Brak plików do indeksacji w {directory}")
        return

    batch_ids = []
    batch_docs = []
    batch_metas = []

    for path in files:
        try:
            if not should_index_file(path):
                print(f"Pominięto (brak zmiany wersji): {path.name}")
                continue

            text = file_text_from_path(path)
            chunks = chunk_text(text)
            print(f"Indeksuję {path.name}: {len(chunks)} fragment(y)")

            for i, chunk in enumerate(chunks):
                doc_id = compute_doc_id(path, i)
                batch_ids.append(doc_id)
                batch_docs.append(chunk)
                batch_metas.append({"zrodlo": path.name, "wersja": file_version(path)})
                # Upsert partiami po np. 500 elementów
                if len(batch_ids) >= 500:
                    kolekcja.upsert(ids=batch_ids, documents=batch_docs, metadatas=batch_metas)
                    batch_ids.clear(); batch_docs.clear(); batch_metas.clear()

        except Exception as e:
            print(f"Błąd parsowania {path.name}: {e}")

    if batch_ids:
        kolekcja.upsert(ids=batch_ids, documents=batch_docs, metadatas=batch_metas)
        print(f"Zapisano ostatnią partię ({len(batch_ids)} fragmentów).")

    print("Indeksacja zakończona.")


if __name__ == "__main__":
    print(f"Używam katalogu dokumentów: {DOKUMENTY_DIR}")
    print("Upewnij się, że masz ustawione OPENAI_API_KEY w .env (tak jak w rag.py).")
    index_directory()