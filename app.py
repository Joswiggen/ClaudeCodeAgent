"""
CodeAgent – Streamlit UI. Logika w modułach: config, graf, chunking,
indexing, retrieval, editing, llm.
"""
import os
import re
from pathlib import Path
import streamlit as st

from config import IGNORE_DIRS
from indexing import index_folder, load_existing_db, reindeksuj_plik
from retrieval import szukaj_hybrydowo, deduplikuj, filtruj_fragmenty, rozszerz_o_powiazane
from editing import zastosuj_wybrane
from graf import wczytaj_graf, graf_do_tekstu
from llm import buduj_llm, zapytaj_claude, edytuj_kod_rag, czat_o_operacjach

st.set_page_config(page_title="CodeAgent", page_icon="🤖", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background-color: #0a0a0a; color: #e8e8e8; }

[data-testid="stSidebar"] { background: #111; border-right: 1px solid #1e1e1e; }
[data-testid="stSidebar"] * { color: #e8e8e8 !important; }

.stTabs [data-baseweb="tab-list"] { background: #111 !important; border-bottom: 1px solid #1e1e1e !important; }
.stTabs [data-baseweb="tab"] { background: #111 !important; color: #444 !important; }
.stTabs [aria-selected="true"] { color: #00ff88 !important; border-bottom: 2px solid #00ff88 !important; }
.stTabs [data-baseweb="tab-panel"] { background: #0a0a0a !important; }

.agent-header { font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800; color: #e8e8e8; letter-spacing: -1px; }
.agent-sub { font-size: 0.75rem; color: #444; letter-spacing: 3px; text-transform: uppercase; margin-bottom: 1.5rem; }

.status-box { background: #111; border: 1px solid #1e1e1e; border-left: 3px solid #00ff88; border-radius: 6px; padding: 0.6rem 1rem; font-family: 'DM Mono', monospace; font-size: 0.78rem; color: #00ff88; margin-bottom: 1rem; }
.status-box.idle { border-left-color: #333; color: #444; }

.chunk-box { background: #0f0f0f; border: 1px solid #1e1e1e; border-radius: 6px; padding: 0.8rem; font-family: 'DM Mono', monospace; font-size: 0.72rem; color: #555; margin-bottom: 0.4rem; white-space: pre-wrap; word-break: break-all; }
.chunk-file { font-size: 0.65rem; color: #333; margin-bottom: 0.3rem; letter-spacing: 1px; text-transform: uppercase; }

.edit-box { background: #0a1a0a; border: 1px solid #1a3a1a; border-radius: 6px; padding: 1rem; font-family: 'DM Mono', monospace; font-size: 0.8rem; color: #aaa; white-space: pre-wrap; word-break: break-all; margin-bottom: 0.5rem; }

.stTextInput input { background: #111 !important; color: #e8e8e8 !important; border: 1px solid #1e1e1e !important; border-radius: 6px !important; font-family: 'DM Mono', monospace !important; }
.stTextInput input:focus { border-color: #00ff88 !important; box-shadow: 0 0 0 1px rgba(0,255,136,0.2) !important; }
.stTextArea textarea { background: #111 !important; color: #e8e8e8 !important; border: 1px solid #1e1e1e !important; border-radius: 6px !important; font-family: 'DM Mono', monospace !important; font-size: 0.8rem !important; }

.stButton > button { background: #e8e8e8 !important; color: #0a0a0a !important; font-family: 'Syne', sans-serif !important; font-weight: 700 !important; border: none !important; border-radius: 6px !important; }
.stButton > button:hover { background: #fff !important; }
.stButton > button[kind="secondary"] { background: #111 !important; color: #e8e8e8 !important; border: 1px solid #1e1e1e !important; }

.msg-user { background: #111; border: 1px solid #1e1e1e; border-radius: 8px 8px 2px 8px; padding: 0.8rem 1rem; margin: 0.5rem 0 0.5rem 3rem; font-size: 0.9rem; }
.msg-ai { background: #0f1a12; border: 1px solid #1a2e1a; border-radius: 2px 8px 8px 8px; padding: 0.8rem 1rem; margin: 0.5rem 3rem 0.5rem 0; font-size: 0.9rem; line-height: 1.6; }
.msg-label { font-size: 0.65rem; color: #333; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 0.3rem; }
.msg-label.ai { color: #00ff88; }

.graph-node { font-family: 'DM Mono', monospace; font-size: 0.75rem; background: #111; border: 1px solid #1e1e1e; border-radius: 4px; padding: 0.3rem 0.6rem; margin: 0.2rem; display: inline-block; color: #aaa; }
.graph-node.func { border-color: #00ff88; color: #00ff88; }
.graph-node.cls { border-color: #ff9500; color: #ff9500; }
.graph-node.imp { border-color: #4a9eff; color: #4a9eff; }

hr { border-color: #1a1a1a !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# GRAF ZALEŻNOŚCI (AST + NetworkX)
# ---------------------------------------------------------------------------

# Wbudowane funkcje Pythona — nie traktujemy ich jako węzłów-funkcji aplikacji.
# Dzięki temu graf nie raportuje np. 'open' czy 'len' jako brakujących funkcji projektu.
try:
    import builtins as _bi
    _PY_BUILTINS = set(dir(_bi))
except Exception:
    pass



# ---------------------------------------------------------------------------
# CLAUDE – CZAT I EDYCJA KODU
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------

st.markdown('<div class="agent-header">🤖 CodeAgent</div>', unsafe_allow_html=True)
st.markdown('<div class="agent-sub">RAG · Graf zależności · Edycja kodu · Claude</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("**API KEY**")
    api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...", key="api_key")

    st.markdown("---")
    st.markdown("**FOLDER Z KODEM**")
    folder_path = st.text_input(
        "Ścieżka do folderu",
        placeholder=r"C:\Users\piotr\Desktop\projekt",
        key="folder_path"
    )

    col1, col2 = st.columns(2)
    with col1:
        btn_index = st.button("⚡ Indeksuj", use_container_width=True, type="primary")
    with col2:
        btn_load = st.button("📂 Wczytaj", use_container_width=True)

    st.markdown("---")
    tryb_hybrydowy = st.checkbox("Hybrydowe wyszukiwanie", value=True)
    uzyw_grafu = st.checkbox("Dołącz kontekst z grafu", value=True)

    st.markdown("---")
    if st.button("🗑️ Wyczyść czat", use_container_width=True):
        st.session_state["historia"] = []
        st.rerun()

    if st.button("🔄 Resetuj bazę", use_container_width=True):
        st.session_state["vectorstore"] = None
        st.session_state["graf"] = None
        st.session_state["indeks_info"] = None
        st.rerun()

    st.markdown("---")
    st.markdown('<div style="color:#333;font-size:0.7rem;">Embeddingi: all-MiniLM-L6-v2 (lokalnie)</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------

for key, val in [("historia", []), ("vectorstore", None), ("graf", None), ("indeks_info", None),
                  ("edit_plik", None), ("edit_fragmenty", None), ("edit_odpowiedz", None),
                  ("edit_wynik_pelny", None),
                  ("edit_operacje", None), ("edit_log", None), ("edit_uwaga", None),
                  ("edit_blad", None),
                  ("edit_zaznaczone", None), ("edit_historia", []), ("edit_ostrzezenia", None),
                  ("edit_instrukcja_zrodlo", None)]:
    if key not in st.session_state:
        st.session_state[key] = val

# ---------------------------------------------------------------------------
# INDEKSOWANIE
# ---------------------------------------------------------------------------

if btn_index:
    if not folder_path:
        st.error("Podaj ścieżkę do folderu.")
    else:
        with st.spinner("Indeksuję kod i buduję graf zależności..."):
            vs, n_chunki, pliki, G = index_folder(folder_path)
        if vs:
            st.session_state["vectorstore"] = vs
            st.session_state["graf"] = G
            st.session_state["indeks_info"] = {"chunki": n_chunki, "pliki": pliki, "folder": folder_path}
            st.success(f"✅ {len(pliki)} plików · {n_chunki} fragmentów · {G.number_of_nodes()} węzłów w grafie")
        else:
            st.error("Nie znaleziono plików. Sprawdź ścieżkę.")

if btn_load:
    if not folder_path:
        st.error("Podaj ścieżkę do folderu.")
    else:
        vs = load_existing_db(folder_path)
        G = wczytaj_graf(folder_path)
        if vs:
            st.session_state["vectorstore"] = vs
            st.session_state["graf"] = G
            st.session_state["indeks_info"] = {"chunki": "?", "pliki": [], "folder": folder_path}
            graf_info = f" · {G.number_of_nodes()} węzłów w grafie" if G else ""
            st.success(f"✅ Baza wczytana{graf_info}")
        else:
            st.warning("Nie znaleziono bazy. Najpierw kliknij ⚡ Indeksuj.")

# ---------------------------------------------------------------------------
# STATUS
# ---------------------------------------------------------------------------

if st.session_state["vectorstore"]:
    info = st.session_state["indeks_info"]
    folder_name = Path(info["folder"]).name
    G = st.session_state["graf"]
    graf_info = f" · Graf: {G.number_of_nodes()} węzłów" if G else ""
    st.markdown(f'<div class="status-box">✓ BAZA AKTYWNA · {folder_name} · {info["chunki"]} fragmentów{graf_info}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="status-box idle">○ BAZA NIEAKTYWNA · Wybierz folder i kliknij Indeksuj</div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# ZAKŁADKI
# ---------------------------------------------------------------------------

tab_czat, tab_graf, tab_edycja = st.tabs(["💬 Czat", "🕸️ Graf zależności", "✏️ Edycja kodu"])

# ============================================================
# ZAKŁADKA: CZAT
# ============================================================

with tab_czat:
    for msg in st.session_state["historia"]:
        if msg["role"] == "user":
            st.markdown(f'<div class="msg-user"><div class="msg-label">TY</div>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="msg-ai"><div class="msg-label ai">AGENT</div>{msg["content"]}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        pytanie = st.text_input(
            "Pytanie", placeholder="np. Jak działa funkcja clean_address_xlsx?",
            label_visibility="collapsed", key="pytanie_input"
        )
    with col_btn:
        btn_wyslij = st.button("Wyślij →", type="primary", use_container_width=True)

    if btn_wyslij and pytanie:
        if not api_key:
            st.error("Podaj klucz API.")
        elif not st.session_state["vectorstore"]:
            st.warning("Najpierw zaindeksuj folder.")
        else:
            with st.spinner("Szukam w kodzie..."):
                # Pobierz kandydatów (szeroko)
                if tryb_hybrydowy:
                    kandydaci = szukaj_hybrydowo(st.session_state["vectorstore"], pytanie, k=15)
                else:
                    kandydaci = st.session_state["vectorstore"].similarity_search(pytanie, k=15)

                # Rozszerz o powiązane (callery/callees) z grafu
                kandydaci = rozszerz_o_powiazane(kandydaci, st.session_state["vectorstore"], st.session_state["graf"])
                kandydaci = deduplikuj(kandydaci)
                liczba_kandydatow = len(kandydaci)

                # Claude filtruje — zostawia tylko niezbędne
                llm_tmp = buduj_llm(api_key)
                fragmenty = filtruj_fragmenty(kandydaci, pytanie, llm_tmp)

            # Kontekst z grafu
            graf_kontekst = ""
            if uzyw_grafu and st.session_state["graf"]:
                G = st.session_state["graf"]
                # Znajdź węzły pasujące do pytania
                slowa = set(re.findall(r'\b\w{3,}\b', pytanie.lower()))
                pasujace = [n for n in G.nodes if any(s in n.lower() for s in slowa)][:5]
                if pasujace:
                    graf_kontekst = graf_do_tekstu(G, pasujace[0] if pasujace else None)

            with st.spinner("Claude analizuje..."):
                odpowiedz = zapytaj_claude(
                    pytanie, fragmenty, st.session_state["historia"],
                    api_key, graf_kontekst, liczba_kandydatow
                )

            st.session_state["historia"].append({"role": "user", "content": pytanie})
            st.session_state["historia"].append({"role": "assistant", "content": odpowiedz})

            with st.expander(f"🔍 Użyte fragmenty ({len(fragmenty)}) {'· Hybrydowe' if tryb_hybrydowy else '· Semantyczne'}"):
                for doc in fragmenty:
                    src = doc.metadata.get("source", "?")
                    st.markdown(f'<div class="chunk-file">{src}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="chunk-box">{doc.page_content}</div>', unsafe_allow_html=True)

            st.rerun()

# ============================================================
# ZAKŁADKA: GRAF ZALEŻNOŚCI
# ============================================================

with tab_graf:
    G = st.session_state["graf"]

    if not G:
        st.info("Zaindeksuj folder aby zobaczyć graf zależności.")
    else:
        col_g1, col_g2 = st.columns([1, 2])

        with col_g1:
            st.markdown(f"**Węzłów:** {G.number_of_nodes()} · **Krawędzi:** {G.number_of_edges()}")

            typy = {}
            for n, d in G.nodes(data=True):
                t = d.get("type", "?")
                typy[t] = typy.get(t, 0) + 1

            for t, cnt in sorted(typy.items(), key=lambda x: -x[1]):
                kolor = {"function": "#00ff88", "class": "#ff9500", "method": "#4a9eff", "module": "#fff", "import": "#555"}.get(t, "#aaa")
                st.markdown(f'<span style="color:{kolor};font-family:DM Mono,monospace;font-size:0.8rem;">■ {t}: {cnt}</span>', unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**Szukaj węzła:**")
            szukaj_wezel = st.text_input("nazwa funkcji / klasy / modułu", key="szukaj_wezel", label_visibility="collapsed")

            if szukaj_wezel:
                pasujace = [n for n in G.nodes if szukaj_wezel.lower() in n.lower()][:20]
                for n in pasujace:
                    d = G.nodes[n]
                    t = d.get("type", "?")
                    css = {"function": "func", "class": "cls", "import": "imp"}.get(t, "")
                    st.markdown(f'<span class="graph-node {css}">{n}</span>', unsafe_allow_html=True)

        with col_g2:
            st.markdown("**Zależności modułów:**")

            # Pokaż moduły i ich importy
            moduly = [(n, d) for n, d in G.nodes(data=True) if d.get("type") == "module"]
            for modul, _ in moduly[:15]:
                importy = [v for u, v, d in G.edges(modul, data=True) if d.get("rel") == "imports"]
                funkcje = [v for u, v, d in G.edges(modul, data=True) if d.get("rel") == "contains" and G.nodes[v].get("type") in ("function", "class")]

                with st.expander(f"📄 {modul} ({len(funkcje)} def, {len(importy)} imports)"):
                    if funkcje:
                        st.markdown("**Definicje:**")
                        for f in funkcje[:20]:
                            t = G.nodes[f].get("type", "")
                            linia = G.nodes[f].get("line", "")
                            css = "func" if t == "function" else "cls"
                            st.markdown(f'<span class="graph-node {css}">{f.split(".")[-1]} (L{linia})</span>', unsafe_allow_html=True)
                    if importy:
                        st.markdown("**Importuje:**")
                        for imp in importy[:10]:
                            st.markdown(f'<span class="graph-node imp">{imp}</span>', unsafe_allow_html=True)

# ============================================================
# ZAKŁADKA: EDYCJA KODU
# ============================================================

with tab_edycja:
    if not st.session_state["vectorstore"]:
        st.info("Zaindeksuj folder aby edytować kod.")
    else:
        info = st.session_state["indeks_info"]
        folder = info["folder"]
        pliki_py = list(Path(folder).rglob("*.py"))
        pliki_py = [p for p in pliki_py if not any(x in str(p) for x in IGNORE_DIRS)]
        pliki_rel = [str(p.relative_to(folder)) for p in pliki_py]

        col_e1, col_e2 = st.columns([1, 2])

        with col_e1:
            st.markdown("**Wybierz plik:**")
            wybrany = st.selectbox("Plik", pliki_rel, label_visibility="collapsed", key="edit_select")

            if wybrany:
                full_path = os.path.join(folder, wybrany)
                try:
                    kod_oryginalny = Path(full_path).read_text(encoding="utf-8")
                except Exception:
                    kod_oryginalny = ""

                # Pokaż funkcje w pliku z grafu
                G = st.session_state["graf"]
                if G:
                    modul = wybrany.replace(os.sep, ".").replace(".py", "")
                    funkcje_w_pliku = [
                        n.split(".")[-1] for n in G.nodes
                        if G.nodes[n].get("file") == wybrany
                        and G.nodes[n].get("type") in ("function", "class")
                    ]
                    if funkcje_w_pliku:
                        st.markdown("**Funkcje/klasy w pliku:**")
                        st.markdown(" ".join([
                            f'<span class="graph-node func">{f}</span>' for f in funkcje_w_pliku[:15]
                        ]), unsafe_allow_html=True)

                st.markdown(f"**{wybrany}** · {len(kod_oryginalny.splitlines())} linii")
                st.markdown("---")

                instrukcja = st.text_area(
                    "Instrukcja dla Claude'a",
                    placeholder="np. Dodaj obsługę błędów do funkcji geocode()\nDodaj docstringi do clean_address_xlsx\nZoptymalizuj pętlę w funkcji index_folder",
                    height=130,
                    key="edit_instrukcja"
                )

                btn_edytuj = st.button("✏️ Edytuj przez RAG", type="primary", use_container_width=True)

                # Przyciski zapisu – aktywne tylko gdy jest gotowy, poprawny wynik
                edit_gotowy = bool(st.session_state.get("edit_wynik_pelny")) and not st.session_state.get("edit_blad")
                col_eb1, col_eb2 = st.columns(2)
                with col_eb1:
                    btn_zapisz = st.button("💾 Zapisz zmiany", use_container_width=True, disabled=not edit_gotowy)
                with col_eb2:
                    btn_odrzuc = st.button("✕ Odrzuć", use_container_width=True,
                                           disabled=not bool(st.session_state.get("edit_operacje")))

                if btn_edytuj and instrukcja:
                    if not api_key:
                        st.error("Podaj klucz API.")
                    else:
                        with st.spinner("Analizuję..."):
                            wynik = edytuj_kod_rag(
                                instrukcja, wybrany, folder,
                                st.session_state["vectorstore"],
                                st.session_state["graf"],
                                api_key
                            )

                        # Zapamiętaj ścieżkę edytowanego pliku
                        st.session_state["edit_plik"] = os.path.join(folder, wybrany)

                        if wynik["typ"] == "pytanie":
                            # Odpowiedź analityczna – pokaż jako wiadomość
                            st.session_state["edit_odpowiedz"] = wynik["odpowiedz"]
                            st.session_state["edit_fragmenty"] = wynik["fragmenty"]
                            for k in ["edit_wynik_pelny", "edit_operacje", "edit_log",
                                      "edit_uwaga", "edit_blad"]:
                                st.session_state[k] = None
                        else:
                            # Edycja kodu — zastosuj listę operacji punktowo
                            st.session_state["edit_odpowiedz"] = None
                            operacje = wynik.get("operacje", [])
                            # Nowa propozycja → reset historii czatu edycji i zaznaczeń
                            st.session_state["edit_historia"] = []

                            if not operacje:
                                st.session_state["edit_operacje"] = []
                                st.session_state["edit_zaznaczone"] = []
                                st.session_state["edit_wynik_pelny"] = None
                                st.session_state["edit_log"] = [
                                    wynik.get("parse_blad") or "Brak operacji do wykonania."
                                ]
                                st.session_state["edit_blad"] = wynik.get("parse_blad")
                                st.session_state["edit_uwaga"] = wynik.get("uwaga", "")
                                st.session_state["edit_ostrzezenia"] = []
                            else:
                                # Domyślnie wszystkie operacje zaznaczone
                                zazn = [True] * len(operacje)
                                nowy_pelny, log, blad, ostrz = zastosuj_wybrane(
                                    kod_oryginalny, operacje, zazn
                                )
                                st.session_state["edit_operacje"] = operacje
                                st.session_state["edit_zaznaczone"] = zazn
                                st.session_state["edit_wynik_pelny"] = nowy_pelny
                                st.session_state["edit_log"] = log
                                st.session_state["edit_blad"] = blad
                                st.session_state["edit_ostrzezenia"] = ostrz
                                st.session_state["edit_uwaga"] = wynik.get("uwaga", "")

                            st.session_state["edit_fragmenty"] = wynik["fragmenty"]
                        st.rerun()

                # Zapisz — tylko ZAZNACZONE operacje
                if btn_zapisz and st.session_state.get("edit_wynik_pelny") and not st.session_state.get("edit_blad"):
                    operacje_all = st.session_state.get("edit_operacje") or []
                    zazn = st.session_state.get("edit_zaznaczone") or []
                    wybrane_idx = [i for i, s in enumerate(zazn) if s]
                    if not wybrane_idx:
                        st.warning("Nie zaznaczono żadnej operacji do zapisu.")
                    else:
                        # Przelicz finalny kod z aktualnych zaznaczeń (na wypadek zmian)
                        nowy_pelny, _, blad_zapis, _ = zastosuj_wybrane(
                            kod_oryginalny, operacje_all, zazn
                        )
                        if blad_zapis:
                            st.error(f"Nie zapisano — zaznaczony podzbiór nie parsuje się: {blad_zapis}")
                        else:
                            try:
                                Path(st.session_state["edit_plik"]).write_text(
                                    nowy_pelny, encoding="utf-8"
                                )
                                with st.spinner("Aktualizuję bazę..."):
                                    reindeksuj_plik(
                                        wybrany, folder,
                                        st.session_state["vectorstore"],
                                        st.session_state["graf"]
                                    )
                                # Zostaw niezaznaczone operacje do dalszej pracy
                                pozostale = [op for i, op in enumerate(operacje_all) if i not in wybrane_idx]
                                st.success(
                                    f"✅ Zapisano {len(wybrane_idx)} zmian w `{wybrany}`"
                                    + (f" · pozostało {len(pozostale)} niezapisanych" if pozostale else "")
                                )
                                if pozostale:
                                    # Niezapisane operacje liczone od nowa względem ZAPISANEGO pliku
                                    kod_po = nowy_pelny
                                    zazn_p = [True] * len(pozostale)
                                    np2, log2, blad2, ostrz2 = zastosuj_wybrane(kod_po, pozostale, zazn_p)
                                    st.session_state["edit_operacje"] = pozostale
                                    st.session_state["edit_zaznaczone"] = zazn_p
                                    st.session_state["edit_wynik_pelny"] = np2
                                    st.session_state["edit_log"] = log2
                                    st.session_state["edit_blad"] = blad2
                                    st.session_state["edit_ostrzezenia"] = ostrz2
                                else:
                                    for k in ["edit_wynik_pelny", "edit_operacje", "edit_log",
                                              "edit_uwaga", "edit_blad", "edit_fragmenty",
                                              "edit_zaznaczone", "edit_ostrzezenia"]:
                                        st.session_state[k] = None
                                    st.session_state["edit_historia"] = []
                                st.rerun()
                            except Exception as e:
                                st.error(f"Błąd zapisu: {e}")

                # Odrzuć
                if btn_odrzuc:
                    for k in ["edit_wynik_pelny", "edit_operacje", "edit_log",
                              "edit_uwaga", "edit_blad", "edit_fragmenty",
                              "edit_zaznaczone", "edit_ostrzezenia"]:
                        st.session_state[k] = None
                    st.session_state["edit_historia"] = []
                    st.rerun()

        with col_e2:
            if wybrany:
                # Odpowiedź analityczna (pytanie)
                if st.session_state.get("edit_odpowiedz"):
                    st.markdown('<div class="msg-ai"><div class="msg-label ai">AGENT</div>' +
                                st.session_state["edit_odpowiedz"] + '</div>', unsafe_allow_html=True)
                    fragmenty_rag = st.session_state.get("edit_fragmenty", [])
                    if fragmenty_rag:
                        with st.expander(f"🔍 Użyte fragmenty ({len(fragmenty_rag)})"):
                            for doc in fragmenty_rag:
                                src = doc.metadata.get("source", "?")
                                st.markdown(f'<div class="chunk-file">{src}</div>', unsafe_allow_html=True)
                                st.markdown(f'<div class="chunk-box">{doc.page_content}</div>', unsafe_allow_html=True)

                # Wynik edycji — lista operacji punktowych z checkboxami
                elif st.session_state.get("edit_operacje") is not None:
                    operacje = st.session_state.get("edit_operacje") or []
                    log = st.session_state.get("edit_log") or []
                    uwaga = st.session_state.get("edit_uwaga") or ""
                    blad = st.session_state.get("edit_blad")
                    ostrzezenia = st.session_state.get("edit_ostrzezenia") or []
                    fragmenty_rag = st.session_state.get("edit_fragmenty", [])

                    # Upewnij się, że lista zaznaczeń ma właściwą długość
                    zazn = st.session_state.get("edit_zaznaczone")
                    if not zazn or len(zazn) != len(operacje):
                        zazn = [True] * len(operacje)
                        st.session_state["edit_zaznaczone"] = zazn

                    tab_ops, tab_pelny, tab_chat, tab_rag = st.tabs(
                        ["🔧 Operacje", "📄 Podgląd", "💬 Czat o zmianach", "🔍 Fragmenty"]
                    )

                    with tab_ops:
                        if not operacje:
                            st.warning("Model nie zwrócił żadnych operacji do wykonania.")
                        else:
                            st.markdown("**Zaznacz operacje do zapisania:**")
                            col_z1, col_z2 = st.columns(2)
                            with col_z1:
                                if st.button("☑ Zaznacz wszystkie", use_container_width=True):
                                    st.session_state["edit_zaznaczone"] = [True] * len(operacje)
                                    st.rerun()
                            with col_z2:
                                if st.button("☐ Odznacz wszystkie", use_container_width=True):
                                    st.session_state["edit_zaznaczone"] = [False] * len(operacje)
                                    st.rerun()

                            nowe_zazn = []
                            for i, op in enumerate(operacje):
                                akcja = op.get("akcja", "?")
                                cel = op.get("nazwa") or op.get("po") or op.get("szukaj", "")[:40]
                                etykieta = {
                                    "zamien": "🔁 zamień",
                                    "wstaw": "➕ wstaw",
                                    "zamien_fragment": "✎ fragment",
                                    "zamien_module_level": "✎ module-level",
                                }.get(akcja, akcja)
                                checked = st.checkbox(
                                    f"{i+1}. {etykieta} · {cel}",
                                    value=zazn[i],
                                    key=f"op_check_{i}"
                                )
                                nowe_zazn.append(checked)
                                with st.expander(f"podgląd kodu operacji {i+1}"):
                                    st.code(op.get("kod", ""), language="python")

                            # Jeśli zaznaczenia się zmieniły → przelicz podzbiór
                            if nowe_zazn != zazn:
                                st.session_state["edit_zaznaczone"] = nowe_zazn
                                np_, log_, blad_, ostrz_ = zastosuj_wybrane(
                                    kod_oryginalny, operacje, nowe_zazn
                                )
                                st.session_state["edit_wynik_pelny"] = np_
                                st.session_state["edit_log"] = log_
                                st.session_state["edit_blad"] = blad_
                                st.session_state["edit_ostrzezenia"] = ostrz_
                                st.rerun()

                            # Status walidacji ZAZNACZONEGO podzbioru
                            n_zazn = sum(nowe_zazn)
                            if blad:
                                st.error(f"⚠ Zaznaczony podzbiór nie parsuje się — zapis zablokowany.\n\n{blad}")
                            elif n_zazn == 0:
                                st.info("Nie zaznaczono żadnej operacji.")
                            else:
                                st.success(f"✓ {n_zazn}/{len(operacje)} zaznaczonych · podzbiór parsuje się poprawnie")

                            # Ostrzeżenia spójności (rename bez callera)
                            for o in ostrzezenia:
                                st.warning(o)

                            if uwaga:
                                st.info(f"ℹ️ {uwaga}")

                    with tab_pelny:
                        nowy_pelny = st.session_state.get("edit_wynik_pelny")
                        st.caption("Podgląd pliku po zastosowaniu ZAZNACZONYCH operacji:")
                        if nowy_pelny:
                            st.code(nowy_pelny, language="python")
                        else:
                            st.warning("Brak wyniku — zaznacz co najmniej jedną operację.")

                    with tab_chat:
                        st.caption("Rozmawiaj o propozycjach — możesz prosić o zmiany, "
                                   "dodanie lub usunięcie operacji.")
                        # Historia czatu edycji
                        for m in st.session_state.get("edit_historia", []):
                            rola = "TY" if m["role"] == "user" else "AGENT"
                            css = "msg-user" if m["role"] == "user" else "msg-ai"
                            lab = "" if m["role"] == "user" else " ai"
                            st.markdown(
                                f'<div class="{css}"><div class="msg-label{lab}">{rola}</div>{m["content"]}</div>',
                                unsafe_allow_html=True
                            )
                        chat_msg = st.text_input(
                            "Wiadomość o zmianach",
                            placeholder="np. zmień nazwę na podziel_ast zamiast podziel_python_ast_2",
                            label_visibility="collapsed",
                            key="edit_chat_input"
                        )
                        if st.button("Wyślij do czatu zmian →", type="primary", use_container_width=True):
                            if not api_key:
                                st.error("Podaj klucz API.")
                            elif chat_msg:
                                with st.spinner("Claude rewiduje propozycje..."):
                                    odp = czat_o_operacjach(
                                        chat_msg, operacje, wybrany, kod_oryginalny,
                                        st.session_state.get("edit_historia", []),
                                        api_key, fragmenty_rag
                                    )
                                # Zapisz turę do historii
                                st.session_state["edit_historia"].append({"role": "user", "content": chat_msg})
                                st.session_state["edit_historia"].append(
                                    {"role": "assistant", "content": odp.get("komentarz") or "(zaktualizowano operacje)"}
                                )
                                nowe_ops = odp.get("operacje", operacje)
                                # Nowe operacje → wszystkie zaznaczone, przelicz
                                zazn2 = [True] * len(nowe_ops)
                                np2, log2, blad2, ostrz2 = zastosuj_wybrane(
                                    kod_oryginalny, nowe_ops, zazn2
                                )
                                st.session_state["edit_operacje"] = nowe_ops
                                st.session_state["edit_zaznaczone"] = zazn2
                                st.session_state["edit_wynik_pelny"] = np2
                                st.session_state["edit_log"] = log2
                                st.session_state["edit_blad"] = blad2
                                st.session_state["edit_ostrzezenia"] = ostrz2
                                if odp.get("uwaga"):
                                    st.session_state["edit_uwaga"] = odp["uwaga"]
                                st.rerun()

                    with tab_rag:
                        st.markdown(f"**Użyte fragmenty ChromaDB ({len(fragmenty_rag)}):**")
                        for doc in fragmenty_rag:
                            src = doc.metadata.get("source", "?")
                            st.markdown(f'<div class="chunk-file">{src}</div>', unsafe_allow_html=True)
                            st.markdown(f'<div class="chunk-box">{doc.page_content}</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div style="color:#333;font-family:DM Mono,monospace;font-size:0.8rem;padding:2rem;text-align:center;">Wpisz instrukcję i kliknij ✏️ Edytuj przez RAG</div>', unsafe_allow_html=True)
                    st.code(kod_oryginalny, language="python")