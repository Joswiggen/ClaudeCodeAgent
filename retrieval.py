"""Wyszukiwanie: hybrydowe, po nazwie symbolu, rozszerzanie o graf."""
import os
import re
import networkx as nx
from langchain_core.documents import Document

from config import TOP_K


def szukaj_hybrydowo(vectorstore, pytanie: str, k: int = TOP_K):
    """
    Hybrydowe wyszukiwanie:
    1. Semantyczne (embedding similarity) – top k
    2. Keyword (BM25-like) – filtrowanie po słowach kluczowych z pytania
    Wyniki są mergowane i deduplikowane.
    """
    # 1. Semantyczne
    sem_wyniki = vectorstore.similarity_search(pytanie, k=k)

    # 2. Keyword – szukaj słów kluczowych z pytania w treści chunków
    slowa = set(re.findall(r'\b\w{3,}\b', pytanie.lower()))
    stop_words = {"jak", "czy", "dla", "jest", "się", "nie", "co", "do", "na", "the", "how", "what", "does"}
    slowa -= stop_words

    wszystkie = vectorstore.similarity_search(pytanie, k=k * 3)
    keyword_wyniki = []
    for doc in wszystkie:
        tekst = doc.page_content.lower()
        trafienia = sum(1 for s in slowa if s in tekst)
        if trafienia >= max(1, len(slowa) // 3):
            keyword_wyniki.append(doc)

    # Merge i deduplikacja po treści
    seen = set()
    merged = []
    for doc in sem_wyniki + keyword_wyniki:
        key = doc.page_content[:200].strip()
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    return merged


def deduplikuj(fragmenty: list) -> list:
    """Usuwa duplikaty po source+name (unikalna tożsamość funkcji), nie po treści."""
    seen = set()
    wynik = []
    for doc in fragmenty:
        src = doc.metadata.get("source", "")
        nazwa = doc.metadata.get("name", "")
        typ = doc.metadata.get("type", "")
        # Klucz: plik + nazwa funkcji. Dla chunków bez nazwy (module_level) użyj typu.
        klucz = f"{src}::{nazwa or typ}"
        if klucz not in seen:
            seen.add(klucz)
            wynik.append(doc)
    return wynik


def filtruj_fragmenty(fragmenty: list, instrukcja: str, llm) -> list:
    """
    Krok filtrowania: Claude ocenia które fragmenty są faktycznie potrzebne.
    Uwzględnia też powiązane funkcje (wywołania, zależności).
    """
    # Najpierw deduplikuj
    fragmenty = deduplikuj(fragmenty)

    if not fragmenty:
        return fragmenty

    lista = ""
    for i, doc in enumerate(fragmenty):
        src = doc.metadata.get("source", "?")
        nazwa = doc.metadata.get("name", "")
        lista += f"\n[{i+1}] ({src}{' – ' + nazwa if nazwa else ''})\n{doc.page_content[:300]}...\n"

    system = """Jesteś filtrem kontekstu kodu. Wybierasz fragmenty potrzebne do pełnej odpowiedzi.

Zaznacz fragment jako potrzebny jeśli:
1. Bezpośrednio odpowiada na pytanie lub jest celem edycji
2. WYWOŁUJE funkcję docelową (caller)
3. JEST WYWOŁYWANA przez funkcję docelową (callee/zależność)
4. Definiuje typ, stałą lub import używany przez funkcję docelową

Odpowiedz TYLKO numerami oddzielonymi przecinkami, np: 1,3,5
Nic więcej."""

    prompt = f"""PYTANIE/INSTRUKCJA: {instrukcja}

DOSTĘPNE FRAGMENTY:
{lista}

Które numery są niezbędne?"""

    try:
        response = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        numery_str = response.content.strip()
        numery = [int(n.strip()) - 1 for n in re.findall(r'\d+', numery_str)]
        wybrane = [fragmenty[i] for i in numery if 0 <= i < len(fragmenty)]
        return wybrane if wybrane else fragmenty[:2]
    except Exception:
        return fragmenty


def rozszerz_o_powiazane(kandydaci: list, vectorstore, graf: nx.DiGraph = None, plik_rel: str = None) -> list:
    """
    Rozszerza kandydatów o powiązane funkcje używając grafu zależności:
    - callees: funkcje WYWOŁYWANE przez kandydatów (graf: contains/imports)
    - callers: funkcje WYWOŁUJĄCE kandydatów (graf: predecessors)
    Fallback bez grafu: similarity search po nazwie funkcji.
    """
    dodatkowe_nazwy = set()

    for doc in kandydaci:
        nazwa = doc.metadata.get("name")
        src = doc.metadata.get("source", "")
        if not nazwa:
            continue

        if graf:
            # Zbuduj pełną nazwę węzła w grafie: modul.nazwa
            modul = src.replace(os.sep, ".").replace(".py", "")
            wezel = f"{modul}.{nazwa}"

            if wezel in graf:
                # Callees — co ta funkcja wywołuje (successors)
                for sasiad in graf.successors(wezel):
                    sasiad_nazwa = sasiad.split(".")[-1]
                    dodatkowe_nazwy.add(sasiad_nazwa)

                # Callers — kto wywołuje tę funkcję (predecessors)
                for poprzednik in graf.predecessors(wezel):
                    poprzednik_nazwa = poprzednik.split(".")[-1]
                    dodatkowe_nazwy.add(poprzednik_nazwa)

    # Usuń nazwy które już mamy w kandydatach
    istniejace = {doc.metadata.get("name") for doc in kandydaci}
    dodatkowe_nazwy -= istniejace

    if not dodatkowe_nazwy:
        return kandydaci

    # Pobierz chunki powiązanych funkcji z ChromaDB
    dodatkowe = []
    kolekcja = vectorstore._collection
    for nazwa in dodatkowe_nazwy:
        wyniki = kolekcja.get(where={"name": nazwa})
        if wyniki and wyniki["documents"]:
            from langchain_core.documents import Document
            for doc_text, meta in zip(wyniki["documents"], wyniki["metadatas"]):
                if plik_rel and meta.get("source") != plik_rel:
                    continue
                dodatkowe.append(Document(page_content=doc_text, metadata=meta))

    return kandydaci + dodatkowe


def pobierz_po_nazwie(instrukcja: str, vectorstore, graf: nx.DiGraph = None,
                      plik_rel: str = None) -> list:
    """
    Retrieval po NAZWIE: wyłuskuje z instrukcji identyfikatory funkcji/klas
    i twardo dociąga ich chunki z ChromaDB (po metadanej 'name'), niezależnie
    od podobieństwa semantycznego. Dokłada też callerów z grafu.

    Rozwiązuje problem, w którym similarity_search na zdaniu typu
    "zmień nazwę funkcji podziel_python_ast" trafia w funkcje O EDYCJI KODU
    zamiast we wskazaną funkcję.
    """
    from langchain_core.documents import Document

    # Kandydaci na identyfikatory: tokeny z podkreśleniami/cyframi lub >=4 znaki
    tokeny = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]{2,}\b', instrukcja))

    # Zbiór realnych nazw definicji znanych aplikacji (z grafu + z ChromaDB)
    znane_nazwy = set()
    if graf:
        for n, d in graf.nodes(data=True):
            if d.get("type") in ("function", "class", "method"):
                znane_nazwy.add(n.split(".")[-1])
    try:
        kolekcja = vectorstore._collection
        wszystko = kolekcja.get()  # metadane wszystkich chunków
        for meta in (wszystko.get("metadatas") or []):
            if meta and meta.get("name"):
                znane_nazwy.add(meta["name"])
    except Exception:
        kolekcja = vectorstore._collection

    # Przetnij tokeny z instrukcji ze znanymi nazwami — to są cele
    cele = tokeny & znane_nazwy
    if not cele:
        return []

    # Dołącz callerów celów z grafu (rename wymaga aktualizacji wywołań)
    if graf:
        for cel in list(cele):
            for n in graf.nodes:
                if n.split(".")[-1] == cel:
                    for poprzednik in graf.predecessors(n):
                        cele.add(poprzednik.split(".")[-1])

    # Pobierz chunki celów z ChromaDB po metadanej 'name'
    wynik = []
    for nazwa in cele:
        try:
            wyniki = kolekcja.get(where={"name": nazwa})
        except Exception:
            continue
        if wyniki and wyniki.get("documents"):
            for doc_text, meta in zip(wyniki["documents"], wyniki["metadatas"]):
                wynik.append(Document(page_content=doc_text, metadata=meta))

    # Priorytet dla chunków z edytowanego pliku, ale nie odrzucaj pozostałych
    # (callery mogą być w innym pliku — przy rename trzeba je też zobaczyć)
    if plik_rel:
        wynik.sort(key=lambda d: 0 if d.metadata.get("source") == plik_rel else 1)

    return wynik
