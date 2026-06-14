import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=r"E:\SII_agent_02\.env")
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

MODEL = "gpt-5-mini"

# ============================================================
# A) Chain-of-thought ze scratchpadem <thinking>
# ============================================================

SYSTEM_COT = """Jesteś agentem diagnozującym incydenty produkcyjne.

Zanim wykonasz jakiekolwiek działanie lub udzielisz odpowiedzi,
przeprowadź wewnętrzną analizę w tagach <thinking>:
  1. Co wiem na pewno z dostępnych danych?
  2. Czego mi brakuje — które narzędzie to uzupełni?
  3. Jaka jest najbardziej prawdopodobna przyczyna?
  4. Jakie jest ryzyko mojego następnego kroku?

Następnie działaj. Odpowiedź końcową pisz poza tagami <thinking>.
Cytuj konkretne dane (logi, metryki) — nie zgaduj."""


def agent_cot(zadanie: str) -> tuple[str, str]:
    """Zwraca (scratchpad, odpowiedź_końcowa)."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_COT},
            {"role": "user", "content": zadanie},
        ],
    )
    pelna = resp.choices[0].message.content or ""
    thinking = re.findall(r"<thinking>(.*?)</thinking>", pelna, re.DOTALL)
    odpowiedz = re.sub(r"<thinking>.*?</thinking>", "", pelna, flags=re.DOTALL).strip()
    scratchpad = thinking[0].strip() if thinking else ""
    return scratchpad, odpowiedz


# ============================================================
# B) Few-shot: przykłady wywołań narzędzi w instrukcji
# ============================================================

SYSTEM_FEW_SHOT = """Jesteś asystentem działu obsługi zamówień.

PRZYKŁADY POPRAWNEGO DZIAŁANIA:

Przykład 1 — poprawienie formatu przed wywołaniem:
  Użytkownik: "sprawdź zamówienie ORD8841"
  → wywołujesz pobierz_zamowienie("ORD-8841")  ← dodajesz myślnik

Przykład 2 — pytanie zamiast zgadywania:
  Użytkownik: "sprawdź moje ostatnie zamówienie"
  → odpowiadasz: "Podaj numer zamówienia (format ORD-XXXX)"
  NIE wywołujesz narzędzia bez pewnego numeru.

Przykład 3 — reakcja na błąd narzędzia:
  Wynik: "BŁĄD: brak zamówienia ORD-0000"
  → informujesz użytkownika i prosisz o weryfikację numeru
  NIE ponawiasz tego samego wywołania bez zmiany argumentów.

Przykład 4 — gdy danych brak w narzędziu:
  Wynik narzędzia: pusty lub "Brak wyników"
  → mówisz: "Nie znalazłem tej informacji. Mogę sprawdzić [X] jeśli podasz [Y]."
  NIE uzupełniasz z własnej wiedzy bez ostrzeżenia."""


def agent_few_shot(zadanie: str) -> str:
    from importlib import import_module
    mod = import_module("02")

    messages = [
        {"role": "system", "content": SYSTEM_FEW_SHOT},
        {"role": "user", "content": zadanie},
    ]
    for _ in range(8):
        resp = client.chat.completions.create(model=MODEL, tools=mod.TOOLS,
                                              messages=messages)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content or ""
        for tc in msg.tool_calls:
            argumenty = json.loads(tc.function.arguments)
            out = mod.WYKONAWCY[tc.function.name](**argumenty)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    return "Limit kroków — eskalacja."


# ============================================================
# C) Role-based reasoning: planner / executor / reviewer
# ============================================================

ROLE = {
    "planner": ("Jesteś architektem rozwiązań. Twój priorytet: kompletność planu "
                "i pokrycie przypadków brzegowych. Zanim zaakceptujesz plan, "
                "zapytaj: 'Co może się nie udać?' Odpowiedz listą kroków."),

    "executor": ("Jesteś precyzyjnym wykonawcą. Realizujesz plan krok po kroku. "
                 "Gdy napotkasz niejednoznaczność — ZATRZYMAJ SIĘ i zgłoś "
                 "problem zamiast zgadywać. Wykonaj i zwróć wynik."),

    "reviewer": ("Jesteś sceptycznym recenzentem. Twoja rola to znalezienie błędów, "
                 "niespójności i pominięć w wyniku executora. "
                 "Oceń wg kryteriów: poprawność, kompletność, bezpieczeństwo. "
                 "Bądź konkretny: wskaż linię lub krok, nie pisz ogólnie."),
}


def wywolaj_role(rola: str, tresc: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": ROLE[rola]},
            {"role": "user", "content": tresc},
        ],
    )
    return resp.choices[0].message.content or ""


def pipeline_z_rolami(zadanie: str) -> str:
    """Planner projektuje → executor realizuje → reviewer ocenia."""
    print("[planner] projektuję plan...")
    plan = wywolaj_role("planner", f"Zadanie: {zadanie}")

    print("[executor] realizuję plan...")
    wynik = wywolaj_role("executor", f"Plan:\n{plan}\n\nRealizuj.")

    print("[reviewer] recenzuję wynik...")
    recenzja = wywolaj_role("reviewer",
                            f"Zadanie: {zadanie}\nWynik:\n{wynik}\n\nOceń.")

    return (f"## Plan\n{plan}\n\n"
            f"## Wynik\n{wynik}\n\n"
            f"## Recenzja\n{recenzja}")


if __name__ == "__main__":
    print("=== A) Chain-of-thought ===")
    scratchpad, odp = agent_cot("Serwis X zwraca 500 od 10 minut, brak alertów z DB.")
    print("THINKING:", scratchpad[:300], "...")
    print("ODPOWIEDŹ:", odp)

    print("\n=== B) Few-shot ===")
    print(agent_few_shot("sprawdź zamówienie ORD8841"))  # celowa literówka w formacie

    print("\n=== C) Role-based reasoning ===")
    print(pipeline_z_rolami(
        "Zaprojektuj i oceń strategię migracji bazy danych z PostgreSQL na MongoDB."
    ))
