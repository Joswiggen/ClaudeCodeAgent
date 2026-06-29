"""Indeksowanie folderu do ChromaDB + budowa grafu."""
import os
import ast
from pathlib import Path
import streamlit as st
import networkx as nx
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import EXTENSIONS, EMBEDDING_MODEL, IGNORE_DIRS
from chunking import podziel_python_ast, podziel_tekst
from graf import buduj_graf, zapisz_graf, _dodaj_plik_do_grafu


def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


def reindeksuj_plik(plik_rel: str, folder_path: str, vectorstore, graf: nx.DiGraph):
    """
    Inkrementalna aktualizacja — usuwa stare chunki pliku z ChromaDB
    i dodaje nowe po zmianach. Aktualizuje też graf.
    """
    from langchain_core.documents import Document

    full_path = os.path.join(folder_path, plik_rel)
    try:
        kod = Path(full_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return

    # 1. Usuń stare chunki tego pliku z ChromaDB
    kolekcja = vectorstore._collection
    stare = kolekcja.get(where={"source": plik_rel})
    if stare and stare["ids"]:
        kolekcja.delete(ids=stare["ids"])

    # 2. Podziel nowy kod i dodaj do ChromaDB
    if plik_rel.endswith(".py"):
        chunki = podziel_python_ast(kod, plik_rel)
    else:
        chunki = podziel_tekst(kod, plik_rel)

    embeddings = load_embeddings()
    if chunki:
        vectorstore.add_documents(chunki)

    # 3. Aktualizuj węzły pliku w grafie
    if graf:
        # Usuń stare węzły tego modułu
        do_usuniecia = [n for n, d in graf.nodes(data=True) if d.get("file") == plik_rel]
        graf.remove_nodes_from(do_usuniecia)
        # Odbuduj przez tę samą ścieżkę co pełny graf — pełne contains + calls +
        # metody + importy (wcześniej ginęły krawędzie 'calls' po reindeksie).
        if plik_rel.endswith(".py"):
            _dodaj_plik_do_grafu(graf, kod, plik_rel)
        zapisz_graf(graf, folder_path)


def index_folder(folder_path: str) -> tuple:
    folder = Path(folder_path)
    if not folder.exists():
        return None, 0, [], None

    chunki = []
    pliki = []

    for ext in EXTENSIONS:
        for plik in folder.rglob(f"*{ext}"):
            if any(p in str(plik) for p in IGNORE_DIRS):
                continue
            try:
                kod = plik.read_text(encoding="utf-8", errors="ignore")
                if not kod.strip():
                    continue
                rel = str(plik.relative_to(folder))
                pliki.append(rel)

                if ext == ".py":
                    chunki.extend(podziel_python_ast(kod, rel))
                else:
                    chunki.extend(podziel_tekst(kod, rel))
            except Exception:
                pass

    if not chunki:
        return None, 0, [], None

    embeddings = load_embeddings()
    db_path = os.path.join(folder_path, "chroma_db")
    vectorstore = Chroma.from_documents(
        documents=chunki, embedding=embeddings, persist_directory=db_path
    )

    # Buduj i zapisz graf
    G = buduj_graf(folder_path)
    zapisz_graf(G, folder_path)

    return vectorstore, len(chunki), pliki, G


def load_existing_db(folder_path: str):
    db_path = os.path.join(folder_path, "chroma_db")
    if not os.path.exists(db_path):
        return None
    embeddings = load_embeddings()
    return Chroma(persist_directory=db_path, embedding_function=embeddings)