"""Graf zależności kodu (AST + NetworkX)."""
import os
import ast
import pickle
from pathlib import Path
import networkx as nx

from config import IGNORE_DIRS, _PY_BUILTINS


def _dodaj_wywolania(G: nx.DiGraph, zrodlo_wezel: str, ast_node, modul: str, rel: str):
    """Dodaje krawędzie 'calls' z węzła źródłowego do wszystkich wołanych funkcji.
    Pomija wbudowane funkcje Pythona (open, len, ...)."""
    for child in ast.walk(ast_node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            cel_nazwa = child.func.id
            if cel_nazwa in _PY_BUILTINS:
                continue  # builtin — nie jest funkcją aplikacji
            cel_wezel = f"{modul}.{cel_nazwa}"
            if not G.has_node(cel_wezel):
                G.add_node(cel_wezel, type="function", file=rel, line=0)
            G.add_edge(zrodlo_wezel, cel_wezel, rel="calls")


def _dodaj_plik_do_grafu(G: nx.DiGraph, kod: str, rel: str):
    """
    Przetwarza JEDEN plik .py do grafu: węzeł modułu, funkcje/klasy (contains),
    metody klas, wywołania (calls) i importy. Wspólna ścieżka dla buduj_graf
    i reindeksuj_plik — gwarantuje, że pełne i inkrementalne budowanie grafu
    dają identyczną strukturę (m.in. krawędzie 'calls' nie giną po reindeksie).
    Zwraca True przy sukcesie, False gdy plik się nie parsuje.
    """
    try:
        tree = ast.parse(kod)
    except Exception:
        return False

    modul = rel.replace(os.sep, ".").replace(".py", "")
    G.add_node(modul, type="module", file=rel)

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nazwa = f"{modul}.{node.name}"
            G.add_node(nazwa, type="function", file=rel, line=node.lineno)
            G.add_edge(modul, nazwa, rel="contains")
            _dodaj_wywolania(G, nazwa, node, modul, rel)

        elif isinstance(node, ast.ClassDef):
            nazwa = f"{modul}.{node.name}"
            G.add_node(nazwa, type="class", file=rel, line=node.lineno)
            G.add_edge(modul, nazwa, rel="contains")

            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    metoda = f"{nazwa}.{item.name}"
                    G.add_node(metoda, type="method", file=rel, line=item.lineno)
                    G.add_edge(nazwa, metoda, rel="contains")
                    _dodaj_wywolania(G, metoda, item, modul, rel)

        elif isinstance(node, ast.Import):
            for alias in node.names:
                G.add_node(alias.name, type="import")
                G.add_edge(modul, alias.name, rel="imports")

        elif isinstance(node, ast.ImportFrom):
            src = node.module or ""
            G.add_node(src, type="import")
            G.add_edge(modul, src, rel="imports")

    return True


def buduj_graf(folder_path: str) -> nx.DiGraph:
    """Buduje graf zależności dla wszystkich plików .py w folderze."""
    G = nx.DiGraph()
    folder = Path(folder_path)

    for plik in folder.rglob("*.py"):
        if any(p in str(plik) for p in IGNORE_DIRS):
            continue
        rel = str(plik.relative_to(folder))
        try:
            kod = plik.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        _dodaj_plik_do_grafu(G, kod, rel)

    return G


def zapisz_graf(G: nx.DiGraph, folder_path: str):
    path = os.path.join(folder_path, "codeagent_graph.pkl")
    with open(path, "wb") as f:
        pickle.dump(G, f)


def wczytaj_graf(folder_path: str) -> nx.DiGraph:
    path = os.path.join(folder_path, "codeagent_graph.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def graf_do_tekstu(G: nx.DiGraph, modul: str = None) -> str:
    """Zamienia fragment grafu na tekst dla kontekstu Claude'a."""
    if modul:
        nodes = list(nx.descendants(G, modul)) + [modul] if modul in G else list(G.nodes)
    else:
        nodes = list(G.nodes)[:100]  # limit

    linie = []
    for n in nodes:
        data = G.nodes[n]
        typ = data.get("type", "?")
        plik = data.get("file", "")
        linia = data.get("line", "")
        sasiedzi = list(G.successors(n))
        linie.append(f"[{typ.upper()}] {n} (plik: {plik}, linia: {linia}) → {', '.join(sasiedzi[:5])}")

    return "\n".join(linie)
