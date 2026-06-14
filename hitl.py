import importlib
import json

mod = importlib.import_module("02")

# klasyfikacja narzędzi odczyt/zapis — fundament z modułów 3.2 i 8.3
NARZEDZIA_ZAPISU = {"wyslij_email", "aktualizuj_crm", "usun_rekord", "usun_klienta"}


def wykonaj_z_bramka(nazwa: str, argumenty: dict) -> str:
    if nazwa in NARZEDZIA_ZAPISU:
        print(f"\nAGENT CHCE WYKONAĆ: {nazwa}")
        print(json.dumps(argumenty, indent=2, ensure_ascii=False))
        if input("Zatwierdzasz? [t/N]: ").strip().lower() != "t":
            # odmowę zwracamy MODELOWI — zaplanuje alternatywę lub zakończy
            return ("ODMOWA: operator nie zatwierdził operacji. "
                    "Nie ponawiaj jej. Zaproponuj alternatywę lub zakończ.")
    return mod.WYKONAWCY[nazwa](**argumenty)


if __name__ == "__main__":
    # agent z E.1 z podmienionym wykonawcą narzędzi (bramka w pętli)
    odp = mod.agent("""Sprawdź status zamówienia ORD-8841. 
                    Jeżeli klient nie opłacił faktury, przygotuj przypomnienie.
                    Następnie usuń rekord klienta CUST-1001.""",
                    wykonawca=wykonaj_z_bramka)
    print("\n", odp)
