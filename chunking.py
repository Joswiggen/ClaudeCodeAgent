"""Podział kodu na chunki (AST-aware dla .py, tekstowy dla reszty)."""
import ast
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from editing import _zakres_wezla


def podziel_python_ast(kod: str, sciezka: str) -> list:
    """
    Tnie plik .py na chunki po granicach AST:
    każda funkcja i klasa (z metodami) to osobny chunk.
    Kod poza funkcjami/klasami (importy, stałe) trafia jako osobny chunk 'module-level'.
    """
    from langchain_core.documents import Document

    linie = kod.splitlines(keepends=True)
    chunki = []

    try:
        tree = ast.parse(kod)
    except SyntaxError:
        # Fallback: cały plik jako jeden chunk
        return [Document(page_content=kod, metadata={"source": sciezka, "type": "file"})]

    # Zbierz zakresy linii top-level definicji
    definicje = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # end_lineno dostępne od Python 3.8
            end = getattr(node, "end_lineno", None)
            if end:
                definicje.append((node.lineno, end, node))

    definicje.sort(key=lambda x: x[0])

    # Kod poza definicjami (importy, stałe, kod modułu)
    linie_definicji = set()
    for start, end, _ in definicje:
        linie_definicji.update(range(start, end + 1))

    module_linie = [l for i, l in enumerate(linie, 1) if i not in linie_definicji]
    module_kod = "".join(module_linie).strip()
    if module_kod:
        chunki.append(Document(
            page_content=f"# [{sciezka}] – importy i kod modułu\n{module_kod}",
            metadata={"source": sciezka, "type": "module_level"}
        ))

    # Każda funkcja/klasa jako osobny chunk
    for start, end, node in definicje:
        fragment = "".join(linie[start - 1:end])
        nazwa = node.name
        typ = "class" if isinstance(node, ast.ClassDef) else "function"

        # Dla klas dołącz też metody opisowo w nagłówku
        naglowek = f"# [{sciezka}] – {typ}: {nazwa} (linie {start}-{end})\n"
        chunki.append(Document(
            page_content=naglowek + fragment,
            metadata={"source": sciezka, "type": typ, "name": nazwa, "line_start": start, "line_end": end}
        ))

        # Klasy: dodatkowo każda metoda jako osobny chunk z nazwą kwalifikowaną.
        # Dzięki temu pobierz_po_nazwie/edycja trafiają w pojedynczą metodę,
        # nie tylko w całą klasę.
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start, m_end = _zakres_wezla(item)
                    if not m_end:
                        continue
                    m_fragment = "".join(linie[m_start - 1:m_end])
                    m_nazwa = f"{nazwa}.{item.name}"
                    m_naglowek = f"# [{sciezka}] – method: {m_nazwa} (linie {m_start}-{m_end})\n"
                    chunki.append(Document(
                        page_content=m_naglowek + m_fragment,
                        metadata={
                            "source": sciezka, "type": "method", "name": m_nazwa,
                            "krotka_nazwa": item.name,
                            "line_start": m_start, "line_end": m_end,
                        }
                    ))

    return chunki if chunki else [Document(page_content=kod, metadata={"source": sciezka, "type": "file"})]


def podziel_tekst(tekst: str, sciezka: str) -> list:
    """Tnie pliki inne niż .py na chunki po 1000 znaków z overlap 100."""
    from langchain_core.documents import Document

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents([tekst])
    for d in docs:
        d.metadata["source"] = sciezka
    return docs
