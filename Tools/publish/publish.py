"""Publishes InkChange. A quick update takes seconds: users fetch only the files that changed (app/mt_update.py).

    python Tools/publish/publish.py "What is new"          quick update: new version, checks, push
    python Tools/publish/publish.py "What is new" --full   the same, and builds and uploads installer and zip
        --number 2.0.0   the version to be, instead of counting on
        --by-hand        without GitHub's own tool: stops before the upload, says what to put on the release page;
                         when installer and zip are really there: publish.py --finish
    python Tools/publish/publish.py "What changed" --page  only the page on GitHub (README.md, docs/page): no new version
    python Tools/publish/publish.py --dry                  only shows what would go out
    python Tools/publish/publish.py --manifest             writes app/manifest.json for a package

The public repository is a folder of its own (.public, never part of this one) with a history of its own.
What must never go out stands in private.txt beside this file, one search word a line; it stays here.
A full package is needed when a model, Python or one of its packages changes: the script notices.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PUBLIC = os.path.join(ROOT, ".public")
VERSION = os.path.join(ROOT, "app", "version.json")
HOME = ("CLAUDE.md", "CARRY ON HERE.txt", "docs/changes/", "docs/ENGINE REPORT", "docs/MODERNIZATION", "docs/ROADMAP", "Tools/dev/lines_ab/", "app/parity/", "Tools/publish/private.txt")
ACCOUNT = b"gameanimeking-coder"
KEYS = r"sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|xai-[A-Za-z0-9]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY"
USERS = r"[A-Za-z]:[\\/]+Users[\\/]+(?!Jose|you\b|name\b|runneradmin)[A-Za-z0-9_.-]+|[A-Za-z0-9_.+-]+@(gmail|outlook|hotmail|yahoo|proton)[a-z.]+"


def say(*a):
    print(*a, flush=True)


def stop(why):
    say("\nSTOPPED: " + why + "\nNothing was published.")
    raise SystemExit(1)


def run(cmd, cwd=ROOT, quiet=False, **k):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", **k)
    if r.returncode and not quiet:
        stop("%s\n%s" % (" ".join(cmd[:3]), (r.stdout + r.stderr).strip()[-600:]))
    return r.stdout.strip()


def gh():
    for p in (shutil.which("gh"), r"C:\Program Files\GitHub CLI\gh.exe", os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Programs\GitHub CLI\gh.exe")):
        if p and os.path.isfile(p):
            return p
    stop("GitHub's own tool is not installed (winget install GitHub.cli), then once: gh auth login")


def files():
    """What goes out: everything Git knows here, without what stays at home."""
    out = run(["git", "-c", "core.quotepath=off", "ls-files"]).split("\n")
    return [p for p in out if p and not p.startswith(HOME) and os.path.isfile(os.path.join(ROOT, p))]


def part_of_program(p):
    """What an installed copy has; the tests and the tools of the author are not in it."""
    return (p.startswith(("app/", "fonts/", "licenses/")) and not re.search(r"(^|/)(selftest|\w+_test)\.py$|/wheels/", p)) or p in (
        "LICENSE", "THIRD-PARTY.md", "START HERE.txt", "InkChange.bat", "translate.bat")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def manifest(notes=""):
    v = json.load(open(VERSION, encoding="utf-8"))
    return {"version": v["version"], "base": v["base"], "notes": notes, "files": {p: sha(os.path.join(ROOT, p)) for p in sorted(files()) if part_of_program(p)}}


# Models the program no longer needs. Nobody has to download anything for that, so they still count
# in the sum as if they were there. Empty this list with the next full version.
GONE = {}
# Models only this PC has so far: no reason for anybody to download anything. Take a line out when the file goes out
# (then --full), and name it in THIRD-PARTY.md.
NOT_YET = {"models/letters/letters.onnx"}                                     # e.g. {"models/inpainting/lama-ink.onnx"}


def base_now():
    """Models, Python and packages, as one sum: when it changes a quick update is not enough."""
    h = hashlib.sha256()
    for top in ("models/inpainting", "models/ocr", "models/judge", "models/letters", "app/models", "runtime/llama"):
        there = {}
        for r, d, fs in os.walk(os.path.join(ROOT, top)):
            for f in fs:
                p = os.path.join(r, f)
                there[os.path.relpath(p, ROOT).replace("\\", "/")] = os.path.getsize(p)
        for p in NOT_YET:
            there.pop(p, None)
        for p, size in GONE.items():
            if p.startswith(top + "/"):
                there.setdefault(p, size)
        for p in sorted(there, key=lambda p: (p.count("/") and p.rsplit("/", 1)[0].split("/"), p)):       # folder by folder, as os.walk goes
            h.update(("%s %d\n" % (p, there[p])).encode())
    site = os.path.join(ROOT, "venv", "Lib", "site-packages")
    h.update("\n".join(sorted(n for n in os.listdir(site) if n.endswith(".dist-info"))).encode())
    return h.hexdigest()


def private():
    """Every file that goes out is searched, also the pictures (for words in them)."""
    p = os.path.join(HERE, "private.txt")
    if not os.path.isfile(p):
        stop("Tools/publish/private.txt is missing: the words that must never go out, one a line.")
    words = [w.strip() for w in open(p, encoding="utf-8") if w.strip() and not w.startswith("#")]
    look, found = re.compile("|".join([KEYS, USERS] + [re.escape(w) for w in words]), re.I), []
    for f in files():
        data = open(os.path.join(ROOT, f), "rb").read()
        data = data.replace(ACCOUNT, b"")                # the account's own name is public
        for text in (data.decode("utf-8", "ignore"), data.decode("utf-16-le", "ignore") if b"\0" in data[:4000] else ""):
            m = look.search(text)
            if m:
                found.append("%s: ...%s..." % (f, text[max(0, m.start() - 20):m.end() + 20].replace("\n", " ")))
                break
        if look.search(f):
            found.append("the name of " + f)
    return found


def copy_out():
    """The public folder becomes exactly what files() says; its .git stays."""
    want = set(files())
    for r, d, fs in os.walk(PUBLIC):
        if ".git" in d:
            d.remove(".git")
        for f in fs:
            p = os.path.relpath(os.path.join(r, f), PUBLIC).replace("\\", "/")
            if p not in want and p != ".gitattributes":
                os.remove(os.path.join(r, f))
    for p in want:
        dst = os.path.join(PUBLIC, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, p), dst)
    with open(os.path.join(PUBLIC, ".gitattributes"), "w", newline="\n") as f:
        f.write("# byte for byte: an update checks the sum of every file\n* -text\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("notes", nargs="?", default="")
    for o in ("--full", "--dry", "--manifest", "--same-version", "--no-tests", "--page", "--by-hand", "--finish"):
        a.add_argument(o, action="store_true")
    a.add_argument("--number", default="")
    a = a.parse_args()
    if a.full:
        NOT_YET.clear()                              # a full version brings every model: the base must count on, or users of the last one never get them
    if a.manifest:
        json.dump(manifest(), open(os.path.join(ROOT, "app", "manifest.json"), "w"))
        print(json.load(open(VERSION, encoding="utf-8"))["version"])
        return
    if a.finish:                                     # the packages are on the release page: now everybody is told
        v = json.load(open(VERSION, encoding="utf-8"))["version"]
        import urllib.request
        there = json.load(urllib.request.urlopen("https://api.github.com/repos/%s/releases/tags/v%s" % (json.load(open(VERSION, encoding="utf-8"))["repo"], v), timeout=30))
        want = {n.replace(" ", "."): os.path.getsize(os.path.join(ROOT, "..", n)) for n in ("InkChange Setup.exe", "InkChange Portable.zip")}
        have = {q["name"]: q["size"] for q in there["assets"] if q["state"] == "uploaded"}
        if any(have.get(n) != size for n, size in want.items()) or there["draft"]:
            stop("The packages are not all on the release page yet: wanted %s, there %s" % (want, have))
        run(["git", "push", "-q", "origin", "HEAD:main"], PUBLIC)
        run(["git", "add", "app/version.json"])
        run(["git", "commit", "-q", "-m", "Published %s" % v], quiet=True)
        say("DONE: %s is out. Everyone sees it the next time InkChange starts." % v)
        return
    bad = private()
    if bad:
        stop("private things in what would go out:\n  " + "\n  ".join(bad[:20]))
    out = files()
    v = json.load(open(VERSION, encoding="utf-8"))
    say("%d files would go out, %.1f MB, %d of them are the program. Nothing private found." % (
        len(out), sum(os.path.getsize(os.path.join(ROOT, p)) for p in out) / 1e6, sum(map(part_of_program, out))))
    if a.dry:
        return
    if not a.notes:
        stop("Say in a few words what is new.")
    if not os.path.isdir(os.path.join(PUBLIC, ".git")):
        stop("The public copy (.public) is missing: git clone the repository into it.")
    mail = run(["git", "config", "user.email"], PUBLIC, quiet=True)
    if not mail.endswith("@users.noreply.github.com"):
        stop("The public copy would show your e-mail address: git -C .public config user.email <number+name>@users.noreply.github.com")
    if a.page:
        run(["git", "pull", "-q", "--ff-only", "origin", "main"], PUBLIC)
        for p in out:
            if p == "README.md" or p.startswith("docs/page/"):
                os.makedirs(os.path.dirname(os.path.join(PUBLIC, p)), exist_ok=True)
                shutil.copyfile(os.path.join(ROOT, p), os.path.join(PUBLIC, p))
        run(["git", "add", "-A"], PUBLIC)
        run(["git", "commit", "-q", "-m", a.notes] + (["-m", os.environ["MT_COMMIT_END"]] if os.environ.get("MT_COMMIT_END") else []), PUBLIC)
        run(["git", "push", "-q", "origin", "HEAD:main"], PUBLIC)
        say("\nDONE: the page is new. The version stays %s, nobody is asked to update." % v["version"])
        return
    tool = gh() if a.full and not a.by_hand else ""
    if tool and subprocess.run([tool, "auth", "status"], capture_output=True).returncode:
        stop("Not signed in to GitHub. Once: gh auth login")
    changed = base_now() != v.get("sum", base_now())
    if changed and not a.full:
        stop("A model or a package has changed. Users need the full download: run it again with --full")
    if not a.no_tests:
        say("Testing...")
        got = subprocess.run([sys.executable, "-X", "utf8", "selftest.py"], cwd=os.path.join(ROOT, "app"), capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        if "ALL GOOD" not in got:
            stop("The self-test found something:\n" + "\n".join(x for x in got.splitlines() if "FAIL" in x)[:800])
    if not a.same_version:
        n = [int(x) for x in v["version"].split(".")]
        v["version"] = a.number or ("%d.%d.%d" % (n[0], n[1] + 1, 0) if a.full else "%d.%d.%d" % (n[0], n[1], n[2] + 1))
        if changed:
            v["base"] += 1
    v["sum"] = base_now()
    json.dump(v, open(VERSION, "w"), indent=1)
    tag = "v" + v["version"]
    news = manifest(a.notes)
    copy_out()
    json.dump(news, open(os.path.join(PUBLIC, "manifest.json"), "w"), indent=0, ensure_ascii=False)
    run(["git", "add", "-A"], PUBLIC)
    run(["git", "commit", "-q", "-m", "%s: %s" % (v["version"], a.notes)] + (["-m", os.environ["MT_COMMIT_END"]] if os.environ.get("MT_COMMIT_END") else []), PUBLIC)
    run(["git", "tag", tag], PUBLIC)
    # the files first, the news about them last: nobody is told of a version that is not there yet
    run(["git", "push", "-q", "origin", tag], PUBLIC)
    if a.full:
        say("Building the packages (a few minutes)...")
        for bat in ("Make Installer.bat", "Make Portable Version.bat"):
            p = os.path.join(ROOT, "..", "InkChange Portable")
            if "Portable" in bat and os.path.isdir(p):
                shutil.rmtree(p)
            run(["cmd", "/c", os.path.join(ROOT, "Tools", bat)], stdin=subprocess.DEVNULL, env=dict(os.environ, MT_NOPAUSE="1"))
        packs = [os.path.abspath(os.path.join(ROOT, "..", n)) for n in ("InkChange Setup.exe", "InkChange Portable.zip")]
        text = a.notes + "\n\nSHA-256\n" + "\n".join("    %s  %s" % (sha(p), os.path.basename(p).replace(" ", ".")) for p in packs)
        if a.by_hand:
            open(os.path.join(ROOT, "..", "InkChange release notes.txt"), "w", encoding="utf-8", newline="\n").write(text)
            say("\nREADY: tag %s is pushed. Make the release from it on GitHub with the two packages and the text in 'InkChange release notes.txt', then: publish.py --finish" % tag)
            return
        say("Uploading %.1f GB..." % (sum(map(os.path.getsize, packs)) / 1e9))
        run([tool, "release", "create", tag, *packs, "--title", "InkChange " + v["version"], "--notes", text, "--latest"], PUBLIC)
    run(["git", "push", "-q", "origin", "HEAD:main"], PUBLIC)
    run(["git", "add", "app/version.json"])
    run(["git", "commit", "-q", "-m", "Published %s: %s" % (v["version"], a.notes)], quiet=True)
    say("\nDONE: %s is out. Everyone sees it the next time InkChange starts." % v["version"])


if __name__ == "__main__":
    main()
