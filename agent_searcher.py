import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI

# ── klienci ──────────────────────────────────────────────────────────────────

load_dotenv(dotenv_path=r"E:\SII_agent_02\.env")
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
OPENAI_MODEL = "gpt-5-mini"

PERPLEXITY_API_KEY = os.environ["PERPLEXITY_API_KEY"]
PERPLEXITY_URL = "https://api.perplexity.ai/chat/completions"
PERPLEXITY_MODEL = "sonar-pro"   # model z dostępem do internetu

# ── narzędzie: wyszukiwanie przez Perplexity ─────────────────────────────────

def research_company(
    nazwa: str,
    branza: str = "",
    kraj: str = "",
    dodatkowe_pytania: list[str] | None = None,
) -> str:
    """
    Odpytuje Perplexity API o informacje na temat firmy.
    Zwraca surowy tekst z wynikami wyszukiwania (z cytowaniami).
    """
    if not PERPLEXITY_API_KEY:
        return "BŁĄD: brak klucza PERPLEXITY_API_KEY w zmiennych środowiskowych."

    kontekst = f"firma: {nazwa}"
    if branza:
        kontekst += f", branża: {branza}"
    if kraj:
        kontekst += f", kraj: {kraj}"

    pytania_dodatkowe = ""
    if dodatkowe_pytania:
        pytania_dodatkowe = "\n".join(f"- {p}" for p in dodatkowe_pytania)
        pytania_dodatkowe = f"\n\nDodatkowo zbadaj:\n{pytania_dodatkowe}"

    prompt = f"""Przeprowadź szczegółowe badanie firmy ({kontekst}).

Zbierz informacje na temat:
1. Ogólny opis firmy — czym się zajmuje, historia, wielkość
2. Pozycja rynkowa i główni konkurenci
3. Ostatnie newsy, osiągnięcia, kontrowersje (ostatnie 12 miesięcy)
4. Kluczowe produkty lub usługi
5. Wyniki finansowe (jeśli publiczne) lub szacunkowa skala działalności
6. Kadra zarządzająca (CEO i kluczowe osoby)
7. Strategia i plany rozwoju {pytania_dodatkowe}

Podaj źródła dla każdej istotnej informacji."""

    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": PERPLEXITY_MODEL,
        "messages": [
            {"role": "system",
             "content": "Jesteś analitykiem biznesowym. Odpowiadaj po polsku, "
                        "dokładnie i z cytowaniami źródeł."},
            {"role": "user", "content": prompt},
        ],
        "return_citations": True,
        "search_recency_filter": "month",
    }

    try:
        resp = requests.post(PERPLEXITY_URL, headers=headers,
                             json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        tresc = data["choices"][0]["message"]["content"]

        # dołącz cytowania jeśli dostępne
        cytowania = data.get("citations", [])
        if cytowania:
            tresc += "\n\n**Źródła:**\n" + "\n".join(
                f"- {c}" for c in cytowania
            )
        return tresc

    except requests.exceptions.Timeout:
        return "BŁĄD: timeout — Perplexity nie odpowiedział w 60 sekund."
    except requests.exceptions.HTTPError as e:
        return f"BŁĄD HTTP {e.response.status_code}: {e.response.text[:300]}"
    except Exception as e:
        return f"BŁĄD: {e}"


# ── definicja narzędzia dla OpenAI ───────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "research_company",
            "description": (
                "Wyszukuje aktualne informacje o firmie w internecie przez Perplexity AI. "
                "Wywołaj to narzędzie, gdy użytkownik poda wystarczające dane "
                "(przynajmniej nazwę firmy), aby przeprowadzić research. "
                "Narzędzie zwraca surowe wyniki z sieci — na ich podstawie "
                "wygenerujesz raport."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "nazwa": {
                        "type": "string",
                        "description": "Pełna nazwa firmy do zbadania.",
                    },
                    "branza": {
                        "type": "string",
                        "description": "Branża lub sektor (opcjonalnie, pomaga zawęzić wyszukiwanie).",
                    },
                    "kraj": {
                        "type": "string",
                        "description": "Kraj lub rynek działania firmy (opcjonalnie).",
                    },
                    "dodatkowe_pytania": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Lista dodatkowych pytań badawczych podanych przez użytkownika.",
                    },
                },
                "required": ["nazwa"],
            },
        },
    }
]

# ── instrukcja systemowa agenta rozmowy ──────────────────────────────────────

SYSTEM_CHAT = """Jesteś profesjonalnym analitykiem biznesowym. Prowadzisz rozmowę
z użytkownikiem, aby zebrać dane potrzebne do raportu o firmie.

ETAP 1 — ZBIERANIE DANYCH:
Zapytaj użytkownika o:
- nazwę firmy (wymagane)
- branżę / sektor (pomocne)
- kraj lub rynek działania (pomocne)
- czy są jakieś konkretne aspekty, które chce zbadać

Nie zadawaj wszystkich pytań naraz. Prowadź naturalną rozmowę.
Gdy masz przynajmniej nazwę firmy i poczujesz, że użytkownik nie ma więcej
do dodania — wywołaj narzędzie `research_company`.

ETAP 2 — PO OTRZYMANIU WYNIKÓW Z NARZĘDZIA:
Wygeneruj profesjonalny raport w Markdown zgodnie z formatem poniżej.
Raport ma być oparty WYŁĄCZNIE na danych z narzędzia — nie uzupełniaj
z własnej wiedzy bez oznaczenia tego faktu.

FORMAT RAPORTU (użyj dokładnie tych nagłówków):

# Raport: [Nazwa Firmy]
*Wygenerowano: [data]*

## 1. Podsumowanie wykonawcze
[3-5 zdań streszczających firmę]

## 2. Profil firmy
[historia, wielkość, lokalizacja, forma prawna]

## 3. Produkty i usługi
[kluczowe oferty]

## 4. Pozycja rynkowa
[udział w rynku, konkurenci, przewagi]

## 5. Wyniki finansowe
[dane finansowe lub skala działalności]

## 6. Kadra zarządzająca
[CEO i kluczowe osoby]

## 7. Aktualności i wydarzenia (ostatnie 12 miesięcy)
[newsy, kontrowersje, osiągnięcia]

## 8. Strategia i plany rozwoju
[kierunki, inwestycje, M&A]

## 9. Ryzyka i szanse
[SWOT lub podobna analiza]

## 10. Źródła
[lista źródeł z Perplexity]

---
*Raport wygenerowany automatycznie przez agenta badawczego.*
*Dane pochodzą z wyszukiwania Perplexity AI — weryfikuj krytyczne informacje.*"""

# ── zapis raportu do pliku .md ────────────────────────────────────────────────

def zapisz_raport(tresc: str, nazwa_firmy: str) -> Path:
    """Zapisuje raport do pliku .md; zwraca ścieżkę."""
    bezpieczna_nazwa = re.sub(r"[^\w\-]", "_", nazwa_firmy.lower())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sciezka = Path(f"raport_{bezpieczna_nazwa}_{timestamp}.md")
    sciezka.write_text(tresc, encoding="utf-8")
    return sciezka


# ── pętla rozmowy w terminalu ─────────────────────────────────────────────────

def chat():
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_CHAT}
    ]
    nazwa_firmy: str = ""

    print("=" * 60)
    print("  Agent badawczy firm")
    print("  Wpisz 'koniec' aby zakończyć bez raportu.")
    print("=" * 60)

    # pierwsze słowo od agenta
    resp = client.chat.completions.create(
        model=OPENAI_MODEL, tools=TOOLS, messages=messages,
    )
    msg = resp.choices[0].message
    messages.append(msg)
    print(f"\nAgent: {msg.content}\n")

    while True:
        # --- wejście użytkownika ---
        try:
            user_input = input("Ty: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nPrzerwano.")
            sys.exit(0)

        if user_input.lower() in {"koniec", "exit", "quit"}:
            print("Zakończono bez generowania raportu.")
            sys.exit(0)

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # --- pętla agentowa (agent może wywołać narzędzie i wrócić do rozmowy) ---
        while True:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL, tools=TOOLS, messages=messages,
            )
            msg = resp.choices[0].message
            messages.append(msg)

            # brak wywołania narzędzia — odpowiedź do użytkownika
            if not msg.tool_calls:
                print(f"\nAgent: {msg.content}\n")

                # sprawdź, czy odpowiedź zawiera gotowy raport (zaczyna się od "# Raport")
                if msg.content and "# Raport" in msg.content:
                    sciezka = zapisz_raport(msg.content, nazwa_firmy or "firma")
                    print("─" * 60)
                    print(f"✅  Raport zapisany: {sciezka.resolve()}")
                    print("─" * 60)
                    sys.exit(0)
                break  # wróć do oczekiwania na input użytkownika

            # wywołanie narzędzia
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                nazwa_firmy = args.get("nazwa", nazwa_firmy)

                print(f"\n[🔍 Perplexity szuka informacji o: {nazwa_firmy}...]\n")

                wynik = research_company(**args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": wynik,
                })

            # po narzędziu wracamy na górę pętli while True
            # (agent dostaje wynik i generuje raport — nie oczekujemy inputu)


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    missing = []
    if not os.environ.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.environ.get("PERPLEXITY_API_KEY"):
        missing.append("PERPLEXITY_API_KEY")
    if missing:
        print(f"❌  Brak zmiennych środowiskowych: {', '.join(missing)}")
        print("    export OPENAI_API_KEY=sk-...")
        print("    export PERPLEXITY_API_KEY=pplx-...")
        sys.exit(1)

    chat()
