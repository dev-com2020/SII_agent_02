import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

load_dotenv(dotenv_path=r"E:\SII_agent_02\.env")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ["OPENAI_API_KEY"],
    model_name="text-embedding-3-small",
)

chroma = chromadb.PersistentClient(path="./wiedza")
kolekcja = chroma.get_or_create_collection("procedury", embedding_function=openai_ef)


# --- indeksowanie (w realu: pipeline na trigger zmiany dokumentu, D.3) ---

def indeksuj(dokumenty: list[dict]) -> None:
    """dokumenty: [{"id":..., "tekst":..., "zrodlo":..., "wersja":...}]"""
    kolekcja.upsert(
        ids=[d["id"] for d in dokumenty],
        documents=[d["tekst"] for d in dokumenty],
        metadatas=[{"zrodlo": d["zrodlo"], "wersja": d["wersja"]} for d in dokumenty],
    )


# --- narzędzie dla agenta ---

def szukaj_w_bazie_wiedzy(zapytanie: str) -> str:
    r = kolekcja.query(query_texts=[zapytanie], n_results=3)
    fragmenty = [f"[{m['zrodlo']} v{m['wersja']}] {d}"
                 for d, m in zip(r["documents"][0], r["metadatas"][0])]
    return "\n---\n".join(fragmenty) or "Brak wyników — przeformułuj zapytanie."


if __name__ == "__main__":
    indeksuj([
        {"id": "proc-1", "zrodlo": "proc-platnosci", "wersja": 3,
         "tekst": "Zamówienie wstrzymane z powodu braku płatności anulujemy "
                  "automatycznie po 14 dniach; wysyłamy 2 przypomnienia."},
        {"id": "proc-2", "zrodlo": "proc-zwroty", "wersja": 1,
         "tekst": "Zwrot przyjmujemy do 30 dni od dostawy; środki wracają "
                  "w 5 dni roboczych od przyjęcia paczki."},
        {"id": "proc-3", "zrodlo": "faq-konto", "wersja": 2,
         "tekst": "Reset hasła: link 'nie pamiętam hasła' na stronie logowania; "
                  "link ważny 24 h."},
    ])

    print(szukaj_w_bazie_wiedzy("ile dni na anulowanie niezapłaconego zamówienia"))

    # Podpięcie do agenta z E.1 — nadpisujemy atrapę realną funkcją RAG:
    import importlib
    mod = importlib.import_module("02")
    mod.WYKONAWCY["szukaj_w_bazie_wiedzy"] = szukaj_w_bazie_wiedzy
    print("\n--- agent z prawdziwym RAG ---")
    # print(mod.agent("Jakie są zasady zwrotów?"))
    # print(mod.agent("Cena pasty do zębów"))
    print(mod.agent("Jaki model AI jest w ćwiczeniu 1.1"))
