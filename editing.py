"""Lokalizacja i edycja kodu: operacje punktowe + walidacja AST."""
import ast

from config import _PY_BUILTINS


def _zakres_wezla(node):
    """Zwraca (start, end) węzła definicji. Start uwzględnia DEKORATORY —
    bez tego zamiana funkcji osierociłaby lub zdublowała @decorator."""
    start = node.lineno
    dekoratory = getattr(node, "decorator_list", [])
    if dekoratory:
        start = min(start, min(d.lineno for d in dekoratory))
    return start, getattr(node, "end_lineno", None)


def znajdz_funkcje_w_pliku(kod: str, nazwa: str):
    """
    Zwraca (linia_start, linia_end) funkcji/klasy/metody o podanej nazwie.

    Obsługuje:
    - nazwy proste: 'funkcja', 'Klasa'
    - nazwy kwalifikowane: 'Klasa.metoda', 'zewnetrzna.wewnetrzna'
    - funkcje zagnieżdżone i definicje w blokach (if/try/with) — przez ast.walk
    - dekoratory wliczone w zakres (start od @decorator)
    - async def, metody, @property, @staticmethod

    Przy nazwie prostej, gdy istnieją duplikaty, zwraca pierwsze wystąpienie
    w kolejności źródłowej (deterministycznie). Nazwa kwalifikowana usuwa tę
    dwuznaczność.
    """
    try:
        tree = ast.parse(kod)
    except Exception:
        return None, None

    DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    # Nazwa kwalifikowana: dopasuj ścieżkę zagnieżdżenia (np. Klasa.metoda)
    if "." in nazwa:
        czesci = nazwa.split(".")

        def szukaj_sciezki(wezel, sciezka):
            """Rekurencyjnie dopasowuje kolejne segmenty nazwy do zagnieżdżonych definicji."""
            if not sciezka:
                return None
            biezacy = sciezka[0]
            for child in ast.iter_child_nodes(wezel):
                if isinstance(child, DEF) and child.name == biezacy:
                    if len(sciezka) == 1:
                        return _zakres_wezla(child)
                    glebiej = szukaj_sciezki(child, sciezka[1:])
                    if glebiej:
                        return glebiej
            return None

        wynik = szukaj_sciezki(tree, czesci)
        if wynik:
            return wynik
        # Fallback: dopasuj sam ostatni segment gdziekolwiek (np. gdy podano tylko 'metoda')
        nazwa = czesci[-1]

    # Nazwa prosta: pierwsze wystąpienie w całym drzewie (też zagnieżdżone/warunkowe)
    najlepszy = None
    for node in ast.walk(tree):
        if isinstance(node, DEF) and node.name == nazwa:
            start, end = _zakres_wezla(node)
            if najlepszy is None or start < najlepszy[0]:
                najlepszy = (start, end)
    return najlepszy if najlepszy else (None, None)


def podmien_funkcje_w_pliku(kod_oryginalny: str, nowa_funkcja: str, linia_start: int, linia_end: int) -> str:
    """Podmienia fragment pliku (linia_start:linia_end) na nową funkcję."""
    linie = kod_oryginalny.splitlines(keepends=True)
    przed = linie[:linia_start - 1]
    po = linie[linia_end:]
    nowe = nowa_funkcja.rstrip("\n") + "\n"
    return "".join(przed) + nowe + "".join(po)


def _znajdz_zakres_module_level(kod: str, fragment_szukany: str):
    """
    Znajduje zakres (start, end) linii kodu poza definicjami funkcji/klas,
    zawierający podany fragment (np. linię ze stałą EXTENSIONS = [...]).
    Zwraca (None, None) jeśli nie znaleziono.
    """
    linie = kod.splitlines()
    szukane_linie = [l.strip() for l in fragment_szukany.strip().splitlines() if l.strip()]
    if not szukane_linie:
        return None, None
    pierwsza = szukane_linie[0]
    for i, l in enumerate(linie):
        if l.strip() == pierwsza:
            start = i + 1
            end = start + len(szukane_linie) - 1
            return start, end
    # Fallback: dopasowanie po prefiksie (np. "EXTENSIONS =")
    if "=" in pierwsza:
        prefiks = pierwsza.split("=")[0].strip()
        for i, l in enumerate(linie):
            if l.strip().startswith(prefiks) and "=" in l:
                return i + 1, i + 1
    return None, None


def zastosuj_operacje(kod_oryginalny: str, operacje: list) -> tuple:
    """
    Aplikuje listę punktowych operacji do pliku, BEZ ruszania reszty.
    Każda operacja to dict:
      - {"akcja": "zamien", "nazwa": "<func/klasa>", "kod": "<nowy kod>"}
      - {"akcja": "wstaw", "po": "<nazwa funkcji>"|null, "kod": "<nowy kod>"}
      - {"akcja": "zamien_fragment", "szukaj": "<oryg. fragment>", "kod": "<nowy>"}

    Operacje 'zamien' są aplikowane od końca pliku (malejące linie startu),
    żeby wcześniejsze podmiany nie psuły numerów linii późniejszych.
    Na końcu wynik jest walidowany przez ast.parse.

    Zwraca (nowy_kod, log_operacji, blad). Jeśli blad != None, nowy_kod
    może być niepoprawny — decyzję o zapisie podejmuje wywołujący.
    """
    log = []

    # 1. Rozdziel operacje: zamiany istniejących bloków vs wstawienia vs fragmenty
    zamiany = []   # (start, end, kod, nazwa)
    wstawienia = []  # (po_nazwa, kod)
    fragmenty_op = []  # (szukaj, kod)

    for op in operacje:
        akcja = op.get("akcja", "zamien")
        if akcja == "zamien":
            nazwa = op.get("nazwa")
            start, end = znajdz_funkcje_w_pliku(kod_oryginalny, nazwa) if nazwa else (None, None)
            if start and end:
                zamiany.append((start, end, op.get("kod", ""), nazwa))
            else:
                log.append(f"✗ zamien '{nazwa}': nie znaleziono w pliku — pominięto")
        elif akcja == "usun":
            nazwa = op.get("nazwa")
            start, end = znajdz_funkcje_w_pliku(kod_oryginalny, nazwa) if nazwa else (None, None)
            if start and end:
                # Usunięcie = zamiana na pusty łańcuch (obsłużone w pętli zamian)
                zamiany.append((start, end, "", f"<usuń> {nazwa}"))
            else:
                log.append(f"✗ usun '{nazwa}': nie znaleziono w pliku — pominięto")
        elif akcja == "wstaw":
            wstawienia.append((op.get("po"), op.get("kod", "")))
        elif akcja in ("zamien_fragment", "zamien_module_level"):
            fragmenty_op.append((op.get("szukaj", ""), op.get("kod", "")))
        else:
            log.append(f"✗ nieznana akcja '{akcja}' — pominięto")

    nowy_kod = kod_oryginalny

    # 2. Zamiany/usunięcia bloków funkcji/klas — od końca pliku
    for start, end, kod_op, nazwa in sorted(zamiany, key=lambda x: x[0], reverse=True):
        if kod_op == "" and nazwa.startswith("<usuń>"):
            # Usuń linie [start, end] całkowicie
            linie = nowy_kod.splitlines(keepends=True)
            nowy_kod = "".join(linie[:start - 1]) + "".join(linie[end:])
            log.append(f"✓ usunięto {nazwa[7:]} (linie {start}-{end})")
        else:
            nowy_kod = podmien_funkcje_w_pliku(nowy_kod, kod_op, start, end)
            log.append(f"✓ zamieniono '{nazwa}' (linie {start}-{end})")

    # 3. Zamiany fragmentów module-level (stałe itp.)
    for szukaj, kod_op in fragmenty_op:
        start, end = _znajdz_zakres_module_level(nowy_kod, szukaj)
        if start and end:
            nowy_kod = podmien_funkcje_w_pliku(nowy_kod, kod_op, start, end)
            log.append(f"✓ zamieniono fragment module-level (linie {start}-{end})")
        else:
            log.append(f"✗ fragment '{szukaj[:40]}...' nie znaleziony — pominięto")

    # 4. Wstawienia nowych funkcji
    for po_nazwa, kod_op in wstawienia:
        kod_op_norm = kod_op.rstrip("\n") + "\n"
        if po_nazwa:
            start, end = znajdz_funkcje_w_pliku(nowy_kod, po_nazwa)
            if end:
                linie = nowy_kod.splitlines(keepends=True)
                wstaw = "\n" + kod_op_norm
                nowy_kod = "".join(linie[:end]) + wstaw + "".join(linie[end:])
                log.append(f"✓ wstawiono nowy blok po '{po_nazwa}' (linia {end})")
                continue
            else:
                log.append(f"⚠ nie znaleziono '{po_nazwa}' — dopisuję na końcu pliku")
        # Brak kotwicy lub nie znaleziono → dopisz na końcu
        nowy_kod = nowy_kod.rstrip("\n") + "\n\n\n" + kod_op_norm
        log.append("✓ dopisano nowy blok na końcu pliku")

    # 5. WALIDACJA AST — sieć bezpieczeństwa niezależna od typu zmiany
    blad = None
    try:
        ast.parse(nowy_kod)
    except SyntaxError as e:
        blad = f"Plik po zmianach nie parsuje się (linia {e.lineno}): {e.msg}"

    return nowy_kod, log, blad


def sprawdz_spojnosc_nazw(kod_oryginalny: str, nowy_kod: str) -> list:
    """
    Wykrywa niespójności po częściowym zastosowaniu operacji — w szczególności
    rename bez callera. Porównuje zbiór nazw definicji (def/class) w kodzie
    oryginalnym i nowym: jeśli jakaś nazwa ZNIKNĘŁA (została przemianowana),
    a w nowym kodzie nadal istnieją wywołania starej nazwy, zgłasza ostrzeżenie.

    Zwraca listę komunikatów ostrzegawczych (pusta = spójne). To analiza
    heurystyczna, świadomie ostrożna: zgłasza tylko realne sieroty-wywołania.
    """
    ostrzezenia = []
    try:
        tree_old = ast.parse(kod_oryginalny)
        tree_new = ast.parse(nowy_kod)
    except SyntaxError:
        return ostrzezenia  # składnię łapie zastosuj_operacje osobno

    def nazwy_definicji(tree):
        nazwy = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nazwy.add(node.name)
        return nazwy

    def nazwy_wywolan(tree):
        wyw = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                wyw[node.func.id] = wyw.get(node.func.id, 0) + 1
        return wyw

    def_old = nazwy_definicji(tree_old)
    def_new = nazwy_definicji(tree_new)
    wyw_new = nazwy_wywolan(tree_new)

    # Nazwy, które zniknęły z definicji (prawdopodobny rename lub usunięcie)
    znikniete = def_old - def_new
    for nazwa in znikniete:
        if nazwa in wyw_new and nazwa not in _PY_BUILTINS:
            ostrzezenia.append(
                f"⚠ Funkcja/klasa '{nazwa}' została przemianowana lub usunięta, "
                f"ale w kodzie nadal są jej wywołania ({wyw_new[nazwa]}×). "
                f"Zaznacz też operację aktualizującą te wywołania."
            )
    return ostrzezenia


def zastosuj_wybrane(kod_oryginalny: str, operacje: list, zaznaczone: list) -> tuple:
    """
    Aplikuje tylko ZAZNACZONE operacje (lista bool równoległa do operacje).
    Zwraca (nowy_kod, log, blad_ast, ostrzezenia_spojnosci).

    Walidacja działa na realnym podzbiorze — czyli widzisz dokładnie to, co
    zostanie zapisane, wraz z ostrzeżeniami o rename bez callera.
    """
    wybrane = [op for op, sel in zip(operacje, zaznaczone) if sel]
    if not wybrane:
        return kod_oryginalny, ["Nie zaznaczono żadnej operacji."], None, []
    nowy_kod, log, blad = zastosuj_operacje(kod_oryginalny, wybrane)
    ostrzezenia = []
    if not blad:
        ostrzezenia = sprawdz_spojnosc_nazw(kod_oryginalny, nowy_kod)
    return nowy_kod, log, blad, ostrzezenia
