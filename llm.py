"""Warstwa LLM: budowa klienta, czat RAG, edycja przez operacje."""
import os
import re
import json
import networkx as nx
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from retrieval import szukaj_hybrydowo, deduplikuj, filtruj_fragmenty, rozszerz_o_powiazane, pobierz_po_nazwie
from editing import zastosuj_operacje
from graf import graf_do_tekstu


def buduj_llm(api_key: str):
    return ChatAnthropic(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        anthropic_api_key=api_key
    )


def zapytaj_claude(pytanie: str, fragmenty: list, historia: list, api_key: str,
                   graf_kontekst: str = "", liczba_kandydatow: int = None) -> str:
    llm = buduj_llm(api_key)

    kontekst = ""
    for i, doc in enumerate(fragmenty):
        src = doc.metadata.get("source", "nieznany")
        kontekst += f"\n--- Fragment {i+1} ({src}) ---\n{doc.page_content}\n"

    graf_sekcja = f"\nGRAF ZALEŻNOŚCI (wybrane węzły):\n{graf_kontekst}\n" if graf_kontekst else ""

    # Informacja o retrievalu — pomaga modelowi nie mylić "okna kontekstu" z "całym projektem"
    if liczba_kandydatow is not None:
        retrieval_info = (
            f"Te {len(fragmenty)} fragmentów to wynik wyszukiwania (RAG) z większej bazy "
            f"(przeszukano {liczba_kandydatow} kandydatów). To NIE jest cały kod projektu — "
            f"to fragmenty dobrane jako najbardziej trafne dla tego pytania."
        )
    else:
        retrieval_info = (
            "Te fragmenty to wynik wyszukiwania (RAG). To NIE jest cały kod projektu — "
            "to fragmenty dobrane jako najbardziej trafne dla tego pytania."
        )

    system = f"""Jesteś ekspertem od analizy i pisania kodu.
Masz dostęp do fragmentów kodu z projektu użytkownika oraz grafu zależności.
{retrieval_info}

ZASADY ODPOWIADANIA:
- Odpowiadaj konkretnie, odwołuj się do rzeczywistego kodu który widzisz.
- Oceniaj WYSTARCZALNOŚĆ względem zadanego pytania, a nie kompletność całego projektu.
  Jeśli dostarczone fragmenty wystarczają, by odpowiedzieć na pytanie — po prostu odpowiedz.
- Zgłaszaj brak fragmentu TYLKO wtedy, gdy jest on faktycznie potrzebny do odpowiedzi
  na TO konkretne pytanie (np. pytanie dotyczy funkcji X, której kodu nie ma we fragmentach).
- NIE wymieniaj funkcji, stałych ani importów niezwiązanych z pytaniem jako "braków"
  czy "niekompletnego kontekstu". Brak nieistotnego fragmentu nie jest wadą odpowiedzi.
- Nie myl "nie ma tego w dostarczonych fragmentach" z "to nie istnieje w projekcie" —
  retriever mógł po prostu nie wybrać danego fragmentu, bo nie był potrzebny.
{graf_sekcja}
FRAGMENTY KODU Z PROJEKTU:
{kontekst}"""

    messages = []
    for msg in historia[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": pytanie})

    lc_messages = [SystemMessage(content=system)]
    for m in messages:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))

    response = llm.invoke(lc_messages)
    return response.content


def edytuj_kod_rag(instrukcja: str, plik_rel: str, folder_path: str,
                   vectorstore, graf: nx.DiGraph, api_key: str) -> dict:
    """
    Edycja kodu przez RAG:
    1. Szuka w ChromaDB chunków pasujących do instrukcji
    2. Filtruje — Claude wybiera tylko niezbędne fragmenty
    3. Dołącza kontekst z grafu
    4. Claude rozpoznaje intencję i odpowiada (pytanie lub edycja)
    """
    llm = buduj_llm(api_key)

    # 0. PRIORYTET — retrieval po nazwie: jeśli instrukcja wskazuje konkretną
    #    funkcję/klasę po nazwie, dociągnij ją twardo (i jej callerów), zanim
    #    zdamy się na similarity search. Bez tego rename gubi wskazaną funkcję.
    po_nazwie = pobierz_po_nazwie(instrukcja, vectorstore, graf, plik_rel)

    # 1. Szukaj chunków z tego konkretnego pliku (kandydaci)
    wszystkie = vectorstore.similarity_search(instrukcja, k=20)
    kandydaci = [d for d in wszystkie if d.metadata.get("source") == plik_rel][:10]

    # Fallback: jeśli brak chunków z pliku, bierz ogólne
    if not kandydaci:
        kandydaci = wszystkie[:6]

    # Cele po nazwie na początek — mają pierwszeństwo i nie mogą wypaść przy filtrowaniu
    kandydaci = po_nazwie + kandydaci

    # Rozszerz o powiązane funkcje z grafu (callery/callees)
    kandydaci = rozszerz_o_powiazane(kandydaci, vectorstore, graf, plik_rel)
    kandydaci = deduplikuj(kandydaci)

    # 2. Filtrowanie — Claude wybiera tylko niezbędne fragmenty
    fragmenty = filtruj_fragmenty(kandydaci, instrukcja, llm)

    # 3. Kontekst z grafu
    graf_kontekst = ""
    if graf:
        modul = plik_rel.replace(os.sep, ".").replace(".py", "")
        slowa = set(re.findall(r'\b\w{3,}\b', instrukcja.lower()))
        pasujace = [n for n in graf.nodes if modul in n and any(s in n.lower() for s in slowa)][:5]
        if pasujace:
            graf_kontekst = graf_do_tekstu(graf, pasujace[0])
        elif modul in graf:
            graf_kontekst = graf_do_tekstu(graf, modul)

    # 3. Zbuduj prompt
    kontekst = ""
    for i, doc in enumerate(fragmenty):
        kontekst += f"\n--- Fragment {i+1} ({doc.metadata.get('source','?')}) ---\n{doc.page_content}\n"

    graf_sekcja = f"\nGRAF ZALEŻNOŚCI:\n{graf_kontekst}\n" if graf_kontekst else ""

    system = f"""Jesteś ekspertem od analizy i edycji kodu Python.
Otrzymujesz fragmenty kodu z projektu, graf zależności i wiadomość od użytkownika.
Fragmenty to wynik wyszukiwania RAG — NIE cały kod projektu, lecz najbardziej trafne
fragmenty dla tej wiadomości.
{graf_sekcja}
KROK 1 – ROZPOZNAJ INTENCJĘ:
Najpierw oceń czy wiadomość to PYTANIE czy INSTRUKCJA EDYCJI.

PYTANIE to: prośba o wyjaśnienie, analiza, "jak działa", "co robi", "czy", "które", "dlaczego", "pokaż mi".
INSTRUKCJA EDYCJI to: polecenie zmiany kodu, "dodaj", "usuń", "zoptymalizuj", "napraw", "zmień", "refaktoryzuj".

KROK 2 – ODPOWIEDZ ODPOWIEDNIO:

Jeśli to PYTANIE:
- Pierwsza linia: TYP: PYTANIE
- Następnie: odpowiedz na pytanie w naturalnym języku, odwołuj się do konkretnych fragmentów kodu
- Oceniaj wystarczalność względem zadanego pytania, nie kompletność całego projektu.
  Zgłaszaj brak fragmentu TYLKO gdy jest faktycznie potrzebny do odpowiedzi na to pytanie.
  Nie wymieniaj funkcji/stałych/importów niezwiązanych z pytaniem jako "braków".

Jeśli to INSTRUKCJA EDYCJI:
- Pierwsza linia: TYP: EDYCJA
- Następnie: WYŁĄCZNIE obiekt JSON (bez markdown, bez ```), w formacie:

{{"operacje": [
  {{"akcja": "zamien", "nazwa": "<funkcja / Klasa / Klasa.metoda>", "kod": "<pełny nowy kod>"}},
  {{"akcja": "wstaw", "po": "<nazwa po której wstawić lub null>", "kod": "<kod nowej definicji>"}},
  {{"akcja": "usun", "nazwa": "<funkcja / Klasa / Klasa.metoda do usunięcia>"}},
  {{"akcja": "zamien_fragment", "szukaj": "<oryginalny fragment module-level, np. linia ze stałą>", "kod": "<nowy fragment>"}}
], "uwaga": "<opcjonalna krótka uwaga dla użytkownika, np. o krokach do ręcznej weryfikacji>"}}

ZASADY OPERACJI:
- "zamien" — podmienia istniejącą funkcję/klasę/metodę. Pole "kod" to PEŁNA nowa
  definicja (z nagłówkiem def/class i ewentualnymi dekoratorami), zachowaj wcięcia.
- NAZWY METOD: aby zmienić pojedynczą metodę klasy, użyj nazwy kwalifikowanej
  "Klasa.metoda" (nie samej "metoda"). Tak samo dla funkcji zagnieżdżonych:
  "funkcja_zewnetrzna.funkcja_wewnetrzna". Dla całej klasy podaj samą nazwę klasy.
- "wstaw" — dodaje NOWĄ funkcję/klasę/metodę, której jeszcze nie ma. "po" wskazuje,
  po której istniejącej definicji ją umieścić (lub null = na końcu pliku).
- "usun" — usuwa istniejącą funkcję/klasę/metodę (podaj nazwę, prostą lub kwalifikowaną).
- "zamien_fragment" — zmienia kod poza funkcjami (stałe jak EXTENSIONS, TOP_K, importy).
  "szukaj" musi DOKŁADNIE odpowiadać istniejącej linii/liniom z fragmentów.
- ZMIANA NAZWY (rename): wygeneruj OSOBNĄ operację "zamien" dla KAŻDEGO miejsca —
  zarówno dla definicji, jak i dla każdej funkcji-callera, w której występuje wywołanie.
  Jeśli w dostarczonych fragmentach widzisz callerów, ujmij ich wszystkich.
- Dołączaj tylko operacje faktycznie potrzebne do wykonania instrukcji.
- Generuj operacje wyłącznie dla kodu, który WIDZISZ we fragmentach. Jeśli wiesz, że
  zmiana dotyczy też miejsc spoza fragmentów, napisz to w polu "uwaga".

FRAGMENTY KODU:
{kontekst}"""

    prompt = f"""Plik: {plik_rel}

WIADOMOŚĆ:
{instrukcja}"""

    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    wynik = response.content.strip()

    # Rozpoznaj typ odpowiedzi
    linie_wyniku = wynik.splitlines()
    typ = "EDYCJA"
    if linie_wyniku and linie_wyniku[0].startswith("TYP:"):
        typ = linie_wyniku[0].replace("TYP:", "").strip()
        linie_wyniku = linie_wyniku[1:]
        wynik = "\n".join(linie_wyniku).strip()

    # Jeśli pytanie – zwróć odpowiedź tekstową
    if typ == "PYTANIE":
        return {
            "typ": "pytanie",
            "odpowiedz": wynik,
            "fragmenty": fragmenty,
            "graf_kontekst": graf_kontekst,
        }

    # Jeśli edycja – sparsuj listę operacji (JSON)
    operacje = []
    uwaga = ""
    parse_blad = None
    # Wytnij ewentualne ```json ... ``` gdyby model jednak je dodał
    wynik_json = wynik.strip()
    wynik_json = re.sub(r'^```(?:json)?\s*', '', wynik_json)
    wynik_json = re.sub(r'\s*```$', '', wynik_json)
    try:
        dane = json.loads(wynik_json)
        operacje = dane.get("operacje", [])
        uwaga = dane.get("uwaga", "") or ""
    except Exception as e:
        # Fallback: brak poprawnego JSON-a — potraktuj całość jako jedną zamianę
        # (zgodność wsteczna ze starym formatem NAZWA: + kod)
        parse_blad = f"Nie udało się sparsować operacji jako JSON: {e}"
        linie_w = wynik.splitlines()
        nazwa_fallback = None
        if linie_w and linie_w[0].startswith("NAZWA:"):
            nazwa_fallback = linie_w[0].replace("NAZWA:", "").strip()
            kod_fallback = "\n".join(linie_w[1:]).strip()
            if nazwa_fallback:
                operacje = [{"akcja": "zamien", "nazwa": nazwa_fallback, "kod": kod_fallback}]
                parse_blad = None

    return {
        "typ": "edycja",
        "odpowiedz": None,
        "operacje": operacje,
        "uwaga": uwaga,
        "parse_blad": parse_blad,
        "raw": wynik,
        "fragmenty": fragmenty,
        "graf_kontekst": graf_kontekst,
    }


def _parsuj_operacje_json(wynik: str) -> tuple:
    """Wspólny parser: wyciąga listę operacji + uwagę z odpowiedzi JSON modelu.
    Zwraca (operacje, uwaga, blad)."""
    wynik_json = wynik.strip()
    wynik_json = re.sub(r'^```(?:json)?\s*', '', wynik_json)
    wynik_json = re.sub(r'\s*```$', '', wynik_json)
    try:
        dane = json.loads(wynik_json)
        return dane.get("operacje", []), (dane.get("uwaga", "") or ""), None
    except Exception as e:
        return [], "", f"Nie udało się sparsować operacji jako JSON: {e}"


def czat_o_operacjach(wiadomosc: str, operacje_biezace: list, plik_rel: str,
                      kod_oryginalny: str, historia_edit: list, api_key: str,
                      fragmenty: list = None) -> dict:
    """
    Konwersacja po wygenerowaniu propozycji. Użytkownik może prosić o zmiany
    w proponowanych operacjach (modyfikacja istniejących, dodanie nowych,
    usunięcie). Claude zwraca ZAKTUALIZOWANĄ pełną listę operacji.

    Zwraca dict: {"operacje": [...], "uwaga": str, "komentarz": str, "blad": str|None}
    - "komentarz" to krótkie wyjaśnienie w naturalnym języku, co zmieniono.
    """
    llm = buduj_llm(api_key)

    fragmenty = fragmenty or []
    kontekst = ""
    for i, doc in enumerate(fragmenty):
        kontekst += f"\n--- Fragment {i+1} ({doc.metadata.get('source','?')}) ---\n{doc.page_content}\n"

    operacje_str = json.dumps({"operacje": operacje_biezace}, ensure_ascii=False, indent=2)

    system = f"""Jesteś asystentem edycji kodu Python. Użytkownik ma już WYGENEROWANE
propozycje zmian (lista operacji) i chce je omówić lub zmodyfikować.

Twoje zadanie: na podstawie wiadomości użytkownika zwróć ZAKTUALIZOWANĄ, PEŁNĄ listę
operacji (nie tylko zmienione — całą, gotową do zastosowania). Możesz: zmodyfikować
istniejącą operację, dodać nową, usunąć zbędną, albo zostawić bez zmian jeśli
użytkownik tylko pyta.

WAŻNE — SPÓJNOŚĆ: jeśli modyfikujesz operację dotyczącą funkcji, której dotyczyła
inna operacja (np. zmieniasz nazwę w definicji), zrewiduj też operacje powiązane
(np. wywołania w callerach), żeby lista pozostała spójna.

Format odpowiedzi — WYŁĄCZNIE obiekt JSON (bez markdown):
{{"operacje": [ ...pełna zaktualizowana lista w tym samym formacie co wejściowa... ],
  "uwaga": "<opcjonalna uwaga>",
  "komentarz": "<1-2 zdania po polsku: co zmieniłeś lub odpowiedź na pytanie>"}}

Formaty operacji (bez zmian):
- {{"akcja": "zamien", "nazwa": "<funkcja/klasa>", "kod": "<pełny nowy kod>"}}
- {{"akcja": "wstaw", "po": "<nazwa lub null>", "kod": "<kod>"}}
- {{"akcja": "zamien_fragment", "szukaj": "<oryg. fragment>", "kod": "<nowy>"}}

OBECNE PROPOZYCJE:
{operacje_str}

FRAGMENTY KODU (kontekst):
{kontekst}"""

    lc = [SystemMessage(content=system)]
    for m in (historia_edit or [])[-6:]:
        if m["role"] == "user":
            lc.append(HumanMessage(content=m["content"]))
        else:
            lc.append(AIMessage(content=m["content"]))
    lc.append(HumanMessage(content=f"Plik: {plik_rel}\n\nWIADOMOŚĆ: {wiadomosc}"))

    response = llm.invoke(lc)
    wynik = response.content.strip()

    # Parsuj — potrzebujemy też pola komentarz
    wynik_json = re.sub(r'^```(?:json)?\s*', '', wynik)
    wynik_json = re.sub(r'\s*```$', '', wynik_json)
    try:
        dane = json.loads(wynik_json)
        return {
            "operacje": dane.get("operacje", operacje_biezace),
            "uwaga": dane.get("uwaga", "") or "",
            "komentarz": dane.get("komentarz", "") or "",
            "blad": None,
        }
    except Exception as e:
        # Nie udało się sparsować — zachowaj obecne operacje, pokaż surową odpowiedź
        return {
            "operacje": operacje_biezace,
            "uwaga": "",
            "komentarz": wynik,
            "blad": f"Nie sparsowano JSON ({e}) — operacje bez zmian.",
        }
