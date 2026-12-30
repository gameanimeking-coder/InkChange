"""
mtengine.eye  -  what is this place: a letter or a drawing, and what lies behind the letters?
=============================================================================================
QIC, Qwen Ink Change (the user's name for it, 2026-12-26): our own model for one purpose, made out of Qwen3.5-0.8B.
The user: the software can not see; take Qwen, strip off what we do not need, make it ours,
and "0.2 in more accuracy and quality of vision and judgement, I will take that time any day".

Built on Qwen3.5-0.8B (Apache-2.0) with all its layers, but of 248,320 words only the 554 our two questions are
made of (Tools/dev/converters/fewer_words.py): 313 MB instead of 533, the same numbers as the original.
Nobody reads an answer: judges of our own stand on what it holds right after the question (1024 numbers),
counted from places our finder offered and from places sorted by eye (app/parity/text/eye_train.py).

    0  its eyes alone (qic_page.onnx) see the whole page once. Where they are sure, that is that
    1  LETTERS   else QIC is asked: the place, and its surroundings with a red frame: writing, or drawing?
    2  BEHIND    for writing outside bubbles: over a person? over scenery? Two answers, both can be yes.
                 What the eyes saw round the writing counts too: the letters hide the very spot in question

Fewer layers were tried: 12 of 24 lose. The eyes alone lose a little on the first question, more on the second.
What is judged a drawing is not erased or painted: it stays as it was drawn.
"""
from __future__ import annotations

import mt_trouble
import base64
import io
import os
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

LETTERS = ("The first picture is a cut-out from a Japanese manga page. The second picture shows its surroundings, the cut-out is marked with a red frame. Does the cut-out show written "
           "Japanese characters or punctuation (dialogue, handwriting or a drawn sound effect), or only a part of the drawing (hair, face, clothes, lines, background)? Answer with one word: TEXT or DRAWING.")
BEHIND = ("The first picture is a cut-out with Japanese writing from a manga page. The second picture shows its surroundings, the writing is marked with a red frame. What is drawn directly behind and "
          "around the writing? PAPER: plain white, black or a speech bubble. PERSON: a person or creature, body, hair, face or clothes. SCENERY: a place, objects, plants, speed lines or a pattern. Answer with one word.")
_KNOWN = _EYES = None


def _path(name):
    from . import paths
    return paths.model("judge", name)


def _known():
    global _KNOWN
    if _KNOWN is None:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eye.npz")) as f:
            _KNOWN = {k: f[k].astype(np.float32) for k in f.files}
    return _KNOWN


def judged(name, rows):
    """name: letters, person, scenery. Above its limit: yes"""
    k = _known()
    s = ((rows - k[name + "_middle"]) / k[name + "_spread"]) @ k[name + "_weight"] + float(k[name + "_start"])
    return s - float(k[name + "_limit"])


# ---------------------------------------------------------------- the whole of QIC, asked

def views(im, box):
    """im: the page (PIL). -> the place by itself, and with its surroundings, the place framed in red"""
    from PIL import Image, ImageDraw

    def big(p, side):
        f = side / max(p.size)
        return p.resize((max(32, round(p.width * f)), max(32, round(p.height * f))), Image.LANCZOS)
    a, b, c, d = box
    p = max(3, int(.15 * max(c - a, d - b)))
    tight = big(im.crop((max(0, a - p), max(0, b - p), min(im.width, c + p), min(im.height, d + p))), 384)
    r = int(1.5 * max(c - a, d - b, 60))
    mx, my = (a + c) // 2, (b + d) // 2
    w = im.crop((mx - r, my - r, mx + r, my + r))
    ImageDraw.Draw(w).rectangle((a - mx + r - 3, b - my + r - 3, c - mx + r + 3, d - my + r + 3), outline=(255, 0, 0), width=max(2, r // 100))
    return tight, big(w, 512)


class Judge:
    """QIC in the llama program the app has already; started when first asked"""

    def __init__(self):
        self.process = self.job = self.mark = None
        self.one = threading.RLock()
        self.twin, self.ready, self.over, self.pages = None, False, False, 0

    def start(self):
        with self.one:
            self._start()

    def _helper(self):
        """A second one beside it: a fifth faster, the same answers to the last digit; a third brings nothing more.
        It takes 1 GB, so only where the card has plenty to spare. Nobody waits for it: it helps once it is there"""
        if os.environ.get("MT_JUDGE_TWIN") == "0":       # little graphics memory (mt_perf.py)
            return None
        if self.twin is None:
            self.twin = Judge()
            self.twin.twin = False                   # it has none of its own

            def begin(twin=self.twin):
                try:
                    import mt_hardware
                    card = mt_hardware.gpu()
                    if os.environ.get("MT_GPU_BACKEND", "").lower() != "cpu" and card and (card["free_mb"] or 0) >= 5000 and not twin.over:
                        twin.start()
                        twin.ready = not twin.over
                except Exception:                    # one will do
                    mt_trouble.note()
                    pass
                if twin.over:
                    twin.stop()
            threading.Thread(target=begin, daemon=True).start()
        return self.twin if self.twin and self.twin.ready else None

    def _start(self):
        import requests
        from . import builtin
        if self.process is not None and self.process.poll() is None:
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = "http://127.0.0.1:%d" % port
        cpu = os.environ.get("MT_GPU_BACKEND", "").lower() == "cpu"
        self.process = subprocess.Popen(
            [builtin.server_path(), "-m", _path("qic.gguf"), "--mmproj", _path("qic_eyes.gguf"), "-ngl", "0" if cpu else "99", "-c", "8192", "-np", "4",
             "-b", "2048", "-ub", "2048", "--embeddings", "--pooling", "last", "--host", "127.0.0.1", "--port", str(port), "--no-webui"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=builtin._one_card(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.job = builtin._end_with_us(self.process)
        began = time.time()
        own = self.process
        while time.time() - began < 60 and own is self.process and own is not None and own.poll() is None:
            try:
                if requests.get(self.url + "/health", timeout=2).status_code == 200:
                    self.mark = requests.get(self.url + "/props", timeout=5).json().get("media_marker") or "<__media__>"
                    return
            except requests.RequestException:
                pass
            time.sleep(0.1)
        if self.over:                                # sent away again while it was starting: the pages were found without it
            if own is not None and own.poll() is None:
                own.terminate()
            return
        self.stop()
        raise RuntimeError("the judge (QIC) did not start")

    def stop(self):
        self.over, self.ready = True, False
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        self.process = None
        if self.twin:
            self.twin.stop()
        self.twin = None

    def _one(self, question, pictures):
        import requests
        data = []
        for p in pictures:
            b = io.BytesIO()
            p.save(b, "PNG")
            data.append(base64.b64encode(b.getvalue()).decode())
        text = ("<|im_start|>user\n" + ("<|vision_start|>%s<|vision_end|>" % self.mark) * 2 + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = requests.post(self.url + "/embeddings", json={"content": {"prompt_string": text, "multimodal_data": data}}, timeout=120).json()
        return np.array(r[0]["embedding"], np.float32).reshape(-1)

    def ask(self, question, im, boxes):
        """-> what QIC holds after the question, one row for each place"""
        self.start()
        # its start costs the card something: not for a few places on a first page
        twin = self._helper() if len(boxes) >= (2 if self.twin or self.pages else 16) else None
        who = [self, twin] if twin else [self]
        with ThreadPoolExecutor(4 * len(who)) as z:
            return np.stack(list(z.map(lambda k: who[k % len(who)]._one(question, views(im, boxes[k])), range(len(boxes)))))


# ---------------------------------------------------------------- its eyes alone: the whole page once

SIDE, HIGH, PATCH = 768, 1440, 16                    # the page is laid out 1440 high and seen in squares of 768


_FIRST = threading.Lock()


def _eyes():
    global _EYES
    with _FIRST:                                     # a page may be made ready beside another
        return _open_eyes()


def _open_eyes():
    global _EYES
    if _EYES is None:
        import mt_vulkan
        _EYES = mt_vulkan.session(_path("qic_page.onnx"), "eyes (QIC)", dims={"n": 1})
    return _EYES


def let_go():
    global _EYES
    _EYES = None


class Page:
    """What the eyes see on a page, 768 numbers for each patch; every place reads off its own part. 0.8 s,
    however many places there are"""

    def __init__(self, rgb):
        H, W = rgb.shape[:2]
        self.f = HIGH / H / PATCH
        w = max(PATCH, int(round(W * HIGH / H / PATCH)) * PATCH)
        z = cv2.resize(np.ascontiguousarray(rgb[..., :3]), (w, HIGH), interpolation=cv2.INTER_AREA if HIGH < H else cv2.INTER_CUBIC)
        wide = max(w, SIDE)
        p = np.full((HIGH, wide, 3), 255, np.uint8)
        p[:, :w] = z
        n = SIDE // PATCH
        self.seen = np.zeros((HIGH // PATCH, wide // PATCH, 768), np.float32)
        best = np.full(self.seen.shape[:2], -1.0)
        g = np.arange(n) + 0.5                       # where squares overlap the one counts that has it farther inside
        g = np.minimum(g, n - g)
        inside = np.minimum(g[:, None], g[None])
        xs = {0, wide - SIDE}
        if wide > 2 * SIDE - 128:
            xs = set(np.linspace(0, wide - SIDE, int(np.ceil((wide - 128) / (SIDE - 128)))).astype(int) // PATCH * PATCH)
        for y in (0, HIGH - SIDE):
            for x in sorted(xs):
                v = _eyes().run(["eye"], {"picture": (p[y:y + SIDE, x:x + SIDE].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]})[0][0].reshape(n, n, -1)
                a, b = y // PATCH, x // PATCH
                m = inside > best[a:a + n, b:b + n]
                self.seen[a:a + n, b:b + n][m] = v[m]
                best[a:a + n, b:b + n][m] = inside[m]

    def row(self, box):
        """The place itself (mean, highest, spread), and three circles round it"""
        F = self.seen
        h, w = F.shape[:2]
        a, b, c, d = (v * self.f for v in box)
        x1, y1 = int(max(0, min(a, w - 1))), int(max(0, min(b, h - 1)))
        x2, y2 = max(int(np.ceil(min(c, w))), x1 + 1), max(int(np.ceil(min(d, h))), y1 + 1)
        q = F[y1:y2, x1:x2].reshape(-1, F.shape[2])

        def around(n, without):
            X1, Y1, X2, Y2 = max(0, x1 - n), max(0, y1 - n), min(w, x2 + n), min(h, y2 + n)
            m = np.ones((Y2 - Y1, X2 - X1), bool)
            m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = not without
            k = F[Y1:Y2, X1:X2][m]
            return k.mean(0) if len(k) else q.mean(0)
        return np.concatenate([q.mean(0), q.max(0), q.std(0), around(1, True), around(3, True),
                               around(max(3, x2 - x1, y2 - y1), False)]).astype(np.float32)

    def rows(self, boxes):
        return np.stack([self.row(b) for b in boxes])

    def letters(self, shape):
        """How much every point of the page looks like writing, above 0 more than not. A judge of our own
        (patch_ in eye.npz, app/parity/text/patches.py) asks each patch by itself; its neighbours have a say"""
        h, w = shape[:2]
        v = judged("patch", self.seen.reshape(-1, self.seen.shape[2])).reshape(self.seen.shape[:2]).astype(np.float32)
        v = cv2.GaussianBlur(v.clip(-6, 8), (0, 0), 0.7)
        m = np.float32([[self.f, 0, self.f / 2 - 0.5], [0, self.f, self.f / 2 - 0.5]])      # point -> patch
        return cv2.warpAffine(v, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


ROUND = 3 * 768                                      # from here on a row speaks of what is round the place


# ---------------------------------------------------------------- the finder's places, sorted

UNSURE = 3.0                                         # the eyes alone are sure beyond this; between, the whole of QIC is asked
BOTH = 3.2                                           # both looks together, for a line whose shape says nothing: scraps up to 3.1, letters from 3.8
NOTHING, PLAIN = 0.5, 3.0                            # Page.letters over the ink of a line: below no text, above plainly one


def _alone(judge, cut, lines):
    """Letters on a net, on dots or on rays look like drawing, and all of QIC says so too. Cut out, alone on white, they do not;
    the streets of a map or a net the cutter fell for still do (cutter.py). -> for each line: is it writing?
    13 columns from 0.4 up, 34 places of drawing on ten real pages up to -1.2 (2026-12-29)"""
    from PIL import Image
    white = np.repeat((255 - 255 * np.clip((cut - 0.3) / 0.4, 0, 1)).astype(np.uint8)[..., None], 3, 2)
    yes = judged("quick", Page(white).rows([q.box for q in lines])) > 0
    some = np.flatnonzero(yes)
    if len(some):
        yes[some] = judged("letters", judge.ask(LETTERS, Image.fromarray(white), [lines[i].box for i in some])) > UNSURE
    return yes


def sort(judge, rgb, lines, sure=lambda q: False, log=lambda s: None, page=None, cut=None):
    """-> the lines (texts.Line) that show letters. Outside bubbles with q["over"]: the set of "person", "scenery" """
    from PIL import Image
    if not lines:
        return lines
    page = page or Page(rgb)
    im = Image.fromarray(np.ascontiguousarray(rgb))
    ask = [q for q in lines if not sure(q)]
    gone = set()
    if ask:
        rows = page.rows([q.box for q in ask])
        v = judged("quick", rows)
        seen = np.array([q.get("seen", 1.0) for q in ask])
        # hardly a letter anywhere in it: a drawing, no question. Unless its lines are print (a pale stamp)
        v[(seen < NOTHING) & np.array([q.get("score", 0) < 3 for q in ask])] = -9.0
        v[(seen < 1.0) & (v < -2.0) & (np.array([q.get("score", 9) for q in ask]) < 1)] = -9.0      # QIC said no to all of these on 46 pages
        # both looks of the eyes agree, the place as a whole and patch by patch: a text
        plain = (seen >= PLAIN) & (v > 1)
        doubt = [i for i in range(len(ask)) if abs(v[i]) < UNSURE and not plain[i] or seen[i] < PLAIN and v[i] >= UNSURE]
        if doubt:
            for i, x in zip(doubt, judged("letters", judge.ask(LETTERS, im, [ask[i].box for i in doubt]))):
                v[i] = x
        # a scrap at the edge of a bubble or a frame: neither look makes much of it, nor does its shape
        shape = np.array([q.get("score", 9) for q in ask])
        v[(v > 0) & ((shape < 1) & (seen + v < BOTH) | (shape < 3) & (seen + v < BOTH - 0.7))] = -9.0
        if cut is not None:
            far = lambda q: max(q.box[2] - q.box[0], q.box[3] - q.box[1]) >= 2.5 * q.em
            back = [i for i in range(len(ask)) if v[i] <= 0 and ask[i].get("cut", 0) > 0.6 and far(ask[i])]
            if back:
                for i, x in zip(back, _alone(judge, cut, [ask[i] for i in back])):
                    if x:
                        v[i] = 1.0
        for q, x in zip(ask, v):
            q["letters"] = float(x)
            if x <= 0:
                gone.add(id(q))
        log("The judge: %d places, %d of them looked at closely, %d are letters" % (len(ask), len(doubt), len(ask) - len(gone)))
    left = [q for q in lines if id(q) not in gone]
    out = [q for q in left if q.where not in ("bubble", "reborn")]
    if out:
        boxes = [q.box for q in out]
        ring = page.rows(boxes)[:, ROUND:]
        v = {n: judged("ring_" + n, ring) for n in ("person", "scenery")}
        # over a person decides what is erased: there QIC is asked wherever the eyes are not sure (as many
        # right as with every place asked: 456 of 486, 2026-12-26)
        doubt = np.flatnonzero(np.abs(v["person"]) < 1.5)
        if len(doubt):
            rows = np.c_[judge.ask(BEHIND, im, [boxes[i] for i in doubt]), ring[doubt]]
            for n in v:
                v[n][doubt] = judged(n, rows)
        yes = {n: v[n] > 0 for n in v}
        for i, q in enumerate(out):
            q["over"] = {n for n in yes if yes[n][i]}
    return left
