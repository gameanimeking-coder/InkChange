"""The update, from a small server that plays GitHub. Everything happens in a temporary folder."""
import hashlib, http.server, json, os, shutil, sys, tempfile, threading, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt_update as U

HERE = os.path.dirname(os.path.abspath(__file__))
T = tempfile.mkdtemp(prefix="mt_update_")
WEB, ROOT, SHELF = (os.path.join(T, n) for n in ("web", "InkChange", "shelf"))
ok = True


def check(name, cond, more=""):
    global ok
    ok = ok and bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond or not more else "  -> %s" % (more,)))


class Quiet(http.server.SimpleHTTPRequestHandler):
    seen = []

    def __init__(self, *a, **k):
        super().__init__(*a, directory=WEB, **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        Quiet.seen.append(self.path)
        super().do_GET()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


def read(path):
    with open(path, "rb") as f:
        return f.read()


def publish(version, files, base=1, notes="Better.", damage=None):
    """files: path -> bytes, the whole program of that version"""
    sums = {p: hashlib.sha256(d).hexdigest() for p, d in files.items()}
    for p, d in files.items():
        if ".." not in p:
            write(os.path.join(WEB, "me", "InkChange", "v" + version, *p.split("/")), b"broken" if p == damage else d)
    write(os.path.join(WEB, "me", "InkChange", "main", "manifest.json"), json.dumps({"version": version, "base": base, "notes": notes, "files": sums}))
    return sums


def stage_now():
    news = U.look(ROOT)
    return U.fetch(news, SHELF, root=ROOT)


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["MT_UPDATE_FROM"] = "http://127.0.0.1:%d" % server.server_port
    one = {"app/version.json": json.dumps({"version": "1.0.0", "base": 1, "repo": "me/InkChange"}).encode(), "app/manga_gui.py": b"import mt_a\n",
           "app/mt_screens.py": b"x = 1\n", "app/mt_a.py": b"a = 1\n", "app/mt_old.py": b"old = 1\n", "fonts/f.ttf": b"f" * 5000, "START HERE.txt": b"hello\r\n"}
    for p, d in one.items():
        write(os.path.join(ROOT, *p.split("/")), d)
    sums = publish("1.0.0", one)
    write(os.path.join(ROOT, "app", "manifest.json"), json.dumps({"files": sums}))
    write(os.path.join(ROOT, "app", "gui_settings.json"), "my keys")
    write(os.path.join(ROOT, "app", "_manual", "page01.json"), "my words")
    mine = lambda: {p: read(os.path.join(ROOT, *p.split("/"))) for p in one if os.path.isfile(os.path.join(ROOT, *p.split("/")))}  # noqa: E731
    check("the newest version: nothing to do", U.look(ROOT) is None)

    two = dict(one, **{"app/version.json": one["app/version.json"].replace(b"1.0.0", b"1.0.1"), "app/mt_a.py": b"a = 2\n", "app/look/new one.png": b"png"})
    del two["app/mt_old.py"]
    publish("1.0.1", two, damage="app/mt_a.py")
    before = mine()
    try:
        stage_now()
        check("a damaged file is refused", False)
    except U.UpdateProblem as e:
        check("a damaged file is refused, nothing is changed", "damaged" in str(e) and mine() == before)
    publish("1.0.1", two)
    news = U.look(ROOT)
    check("a newer version is seen, with its notes", news and news["version"] == "1.0.1" and news["notes"] == "Better." and not news["full"])
    Quiet.seen.clear()
    stage, files = stage_now()
    check("only what changed is fetched", sorted(files) == ["app/look/new one.png", "app/mt_a.py", "app/version.json"] and len(Quiet.seen) == 4, Quiet.seen)
    check("until then the program is untouched", mine() == before)
    U.helper(stage, 0, ROOT, again=False)
    got = U.result(SHELF)
    check("put in place", got == {"ok": True, "version": "1.0.1", "files": 4} and read(os.path.join(ROOT, "app", "mt_a.py")) == b"a = 2\n"
          and os.path.isfile(os.path.join(ROOT, "app", "look", "new one.png")) and U.here(ROOT)["version"] == "1.0.1", got)
    check("a file that is gone from the program goes", not os.path.exists(os.path.join(ROOT, "app", "mt_old.py")))
    check("settings and wording are not touched", read(os.path.join(ROOT, "app", "gui_settings.json")) == b"my keys" and read(os.path.join(ROOT, "app", "_manual", "page01.json")) == b"my words")
    check("the news is told once", U.result(SHELF) is None and U.look(ROOT) is None)

    bad = dict(two, **{"app/version.json": one["app/version.json"].replace(b"1.0.0", b"1.0.2"), "app/mt_a.py": b"def broken(:\n", "app/mt_more.py": b"m = 1\n"})
    publish("1.0.2", bad)
    before = {p: read(os.path.join(ROOT, *p.split("/"))) for p in two}
    stage, _f = stage_now()
    U.helper(stage, 0, ROOT, again=False)
    got = U.result(SHELF)
    check("a version that does not start: the one before is back, all of it", got and not got["ok"] and "does not start" in got["why"]
          and {p: read(os.path.join(ROOT, *p.split("/"))) for p in two} == before and not os.path.exists(os.path.join(ROOT, "app", "mt_more.py")), got)
    publish("1.0.3", dict(two, **{"app/version.json": one["app/version.json"].replace(b"1.0.0", b"1.0.3")}))
    stage, _f = stage_now()
    write(os.path.join(stage, "new", "app", "version.json"), "{}")
    U.helper(stage, 0, ROOT, again=False)
    got = U.result(SHELF)
    check("a file changed while it waited is refused", got and not got["ok"] and U.here(ROOT)["version"] == "1.0.1", got)
    for evil in ("../out.txt", "app/gui_settings.json", "C:/x.txt", "app/../../x", "venv/x.py", "app/_manual/x", "/x"):
        publish("1.0.4", dict(two, **{evil: b"x"}))
        try:
            U.look(ROOT)
            check("refused: " + evil, False)
        except U.UpdateProblem:
            pass
    check("files outside the program, or of the user, are refused", ok)
    publish("2.0.0", two, base=2)
    check("a new model or package: the full download is needed", U.look(ROOT)["full"])
    publish("1.0.0", one)
    check("an older version is no update", U.look(ROOT) is None)
    check("1.0.10 is newer than 1.0.9", U.number("1.0.10") > U.number("1.0.9"))
    os.makedirs(os.path.join(ROOT, ".git"))
    check("the author's own folder is known", U.source_folder(ROOT))
    server.shutdown()
    try:
        U.look(ROOT)
        check("no internet: said plainly", False)
    except U.UpdateProblem as e:
        check("no internet: said plainly", "reached" in str(e))


try:
    main()
except Exception:                                                     # noqa: BLE001
    traceback.print_exc()
    ok = False
shutil.rmtree(T, ignore_errors=True)
print("\nALL PASS" if ok else "\nFAILURES")
raise SystemExit(0 if ok else 1)
