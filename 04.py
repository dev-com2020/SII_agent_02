import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv(dotenv_path=r"E:\SII_agent_02\.env")
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-5-mini"


class Podzadanie(BaseModel):
    rola: str
    zlecenie: str


class Plan(BaseModel):
    podzadania: list[Podzadanie]


def triage_planu(zadanie: str, max_podagentow: int = 4) -> list[Podzadanie]:
    resp = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system",
             "content": (f"Podziel zadanie na 2-{max_podagentow} niezależnych "
                         "podzadań dla specjalistów. Każde zlecenie musi być "
                         "kompletne i samowystarczalne.")},
            {"role": "user", "content": zadanie},
        ],
        response_format=Plan,
    )
    plan = resp.choices[0].message.parsed
    if plan is None or not plan.podzadania:
        # awaryjnie: jedno podzadanie = całe zadanie
        return [Podzadanie(rola="generalista", zlecenie=zadanie)]
    return plan.podzadania[:max_podagentow]  # twardy limit po stronie kodu


# --- worker ---

def podagent(rola: str, zlecenie: str) -> str:
    """Worker: czysty kontekst, wąska rola, zwraca skondensowany wynik."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system",
             "content": (f"Jesteś specjalistą: {rola}. Wykonaj zlecenie i zwróć "
                         "zwięzły raport (max 200 słów): wynik, źródła/dane, "
                         "wątpliwości.")},
            {"role": "user", "content": zlecenie},
        ],
    )
    return resp.choices[0].message.content or ""


# --- orkiestrator ---

def orkiestrator(zadanie: str) -> str:
    plan = triage_planu(zadanie)
    print(f"[plan] {json.dumps([p.model_dump() for p in plan], ensure_ascii=False, indent=2)}")

    # w realu: równolegle (asyncio / ThreadPoolExecutor)
    raporty = [f"## {p.rola}\n{podagent(p.rola, p.zlecenie)}" for p in plan]

    # synteza — orkiestrator widzi tylko raporty, nie pełne przebiegi workerów
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system",
             "content": ("Zsyntetyzuj raporty podagentów w spójną odpowiedź. "
                         "Zaznacz rozbieżności między raportami, jeśli występują.")},
            {"role": "user",
             "content": f"Zadanie: {zadanie}\n\n" + "\n\n".join(raporty)},
        ],
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    print(orkiestrator(
        "Porównaj trzy podejścia do pamięci agenta (RAG wektorowy, graf wiedzy, "
        "notatki plikowe) pod kątem złożoności wdrożenia i ryzyk bezpieczeństwa."
    ))
