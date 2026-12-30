"""What is printed in a book and is no part of its story: it stays as drawn (user, 2026-12-29: "do it all").

  imprint       the page with publisher, address and rights: all of it
  credits       原作：..., the publisher's mark, on a page where nobody speaks
  notice        "this story is fiction ..." in the margin
  running title the name of the book or chapter beside or under the panels, page after page

By what a line says and where it stands, never by its size alone. What somebody says in a bubble is always story.
"""
from __future__ import annotations

import re

import mt_trouble

_IMPRINT = ("発行[者所人日]|電子版発行", "印刷(所|・製本)|製本所", "株式会社|出版社", "〒|TEL|ＴＥＬ", "無断|複製|転載|公衆送信|私的使用", "著作権|©|ＯＲ[ａ-ｚ]", "ISBN|ＩＳＢＮ|定価", "装[丁幀]|編集[者部）)]")
_NOTICE = re.compile("フィクションです|実在の(人物|団体|事件)|(人物|団体|事件|地名)[^。]{0,14}(は|と|には?)[^。]{0,6}関係(あり|ござい|が?な)|無断(転載|複製|使用)|本書の(内容|一部)")
_CREDIT = re.compile("^(原作|漫画|作画|著者?|キャラクター原案|キャラ|構成|脚本|原案|イラスト|装丁|編集)+[^。！？!?]{0,24}$|ＣＯＭＩＣ|COMIC|コミックス$")
_CHAPTER = re.compile("^第[0-9０-９一二三四五六七八九十百]{1,4}[話章回巻幕]")


def _bare(text):
    return "".join((text or "").split())


def is_label(text):
    """原作, 漫画 in a small frame of its own: a label on a title page, nobody says it"""
    return bool(re.fullmatch("[原作漫画案著者構成脚本]{1,4}", _bare(text)))


def is_chapter(text):
    """第３話..., the beginning of an entry in a list of chapters"""
    return bool(_CHAPTER.match(_bare(text)))


def ends_as_name(text):
    """The end of a name (…開拓ライフ, …第２話), not of something said: that ends in a verb or in ！？。…"""
    import mt_context
    t = _bare(text)
    if not t or re.search("[！？!?…。]|．{2,}|[ー―~～]$", t):
        return False
    if re.search("第[0-9０-９一二三四五六七八九十百]{1,4}[話章回巻幕]$", t):
        return True
    try:
        words = [w for w in mt_context._tag(t) if getattr(w.feature, "pos1", "") not in ("補助記号", "記号", "空白")]
    except Exception:                                # no dictionary: stays a speech
        mt_trouble.note()
        return False
    return bool(words) and getattr(words[-1].feature, "pos1", "") in ("名詞", "接尾辞")


def _outside(box, panels, shape):
    """Beside, over or under all panels of the page"""
    # the panel finder is told where text stands, and may stretch a panel over a title in the margin (d 040): one that
    # ends right at a text at the edge of the page does not count for it
    h, w = shape[:2]
    if box[2] < 0.06 * w or box[0] > 0.94 * w or box[3] < 0.05 * h or box[1] > 0.95 * h:
        ends = lambda p: min(abs(box[0] - p[0]), abs(box[2] - p[0] - p[2]), abs(box[1] - p[1]), abs(box[3] - p[1] - p[3])) < 8
        panels = [p for p in panels if not ends(p)]
    if not panels:
        return False
    x1, y1, x2, y2 = min(p[0] for p in panels), min(p[1] for p in panels), max(p[0] + p[2] for p in panels), max(p[1] + p[3] for p in panels)
    return box[2] <= x1 + 4 or box[0] >= x2 - 4 or box[3] <= y1 + 4 or box[1] >= y2 - 4


def leave(regions, units, panels, det, shape, log=lambda s: None):
    """-> the regions that are story"""
    import mt_bubbles
    box = lambda r: tuple(int(v) for v in r.xyxy)
    spoken = {id(r) for r in regions if not is_label(r.text) and (lambda i: i is not None and not mt_bubbles.is_sign(i, det))(mt_bubbles.bubble_of(box(r), det or []))}
    every = " ".join(_bare(u.text) for u in units)
    if not spoken and sum(bool(re.search(p, every)) for p in _IMPRINT) >= 3:
        for r in regions:
            log("left as drawn (the imprint): %s" % r.text)
        return []
    panels = [tuple(p[:4]) for p in panels] if panels is not None else []
    credits = not spoken and any(_CREDIT.search(_bare(r.text)) for r in regions)
    kept = []
    for r in regions:
        t, b, why = _bare(r.text), box(r), ""
        if id(r) in spoken:
            pass
        elif _NOTICE.search(t):
            why = "a notice"
        elif not spoken and (_CREDIT.search(t) or credits and (len(t) <= 4 or re.search("原[案作]|漫画|作画", t))):
            why = "credits"
        elif _outside(b, panels, shape) and min(b[2] - b[0], b[3] - b[1]) < 60 and len(t) >= 3 and ends_as_name(t):
            why = "a running title"
        if why:
            log("left as drawn (%s): %s" % (why, r.text))
        else:
            kept.append(r)
    return kept


if __name__ == "__main__":
    from types import SimpleNamespace as NS
    import mt_bubbles
    say = lambda t, *b: NS(text=t, xyxy=b)
    P = [(100, 100, 800, 500), (100, 650, 800, 600)]
    mt_bubbles.bubble_of = lambda b, det: 0 if b[0] == 300 else None
    mt_bubbles.is_sign = lambda i, det: False
    left = lambda rs, p=P: [r.text for r in leave(rs, rs, p, [1], (1400, 1000))]
    talk = say("この国から出て行け", 300, 200, 340, 400)
    ok = {
        "a running title beside the panels stays, a speech does not": left([talk, say("トカゲを召喚した聖獣使い第２話", 20, 200, 45, 600)]) == [talk.text],
        "...also when a panel was stretched over it": left([talk, say("トカゲを召喚した聖獣使い第２話", 9, 109, 35, 463)], [(100, 100, 800, 500), (8, 108, 612, 876)]) == [talk.text],
        "what is told in the margin is story": len(left([talk, say("その頃、王都では戦いが始まっていた", 20, 200, 45, 600)])) == 2,
        "the fiction notice stays, in a bubble it is said": left([talk, say("この物語はフィクションです。", 200, 1300, 600, 1320), say("この物語はフィクションです", 300, 700, 340, 900)]) == [talk.text, "この物語はフィクションです"],
        "an imprint stays whole": left([say("発行者梶本雄介", 1, 1, 9, 9), say("株式会社アルファポリス", 1, 20, 9, 30), say("無断複製を禁じます", 1, 40, 9, 50)], []) == [],
        "credits stay where nobody speaks": left([say("漫画：水月とーこ", 200, 200, 300, 230), say("作", 200, 300, 230, 330)]) == [] and len(left([talk, say("漫画", 200, 200, 300, 230)])) == 2,
        "a name in a panel is story": len(left([talk, say("魔法騎士団", 200, 200, 230, 400)])) == 2,
        "chapters": is_chapter("第１話 ００３トカゲ") and not is_chapter("第一印象は最悪だ"),
    }
    for name, fine in ok.items():
        print("  PASS " if fine else "  FAIL ", name)
    print("ALL PASS" if all(ok.values()) else "FAILURES")
    raise SystemExit(0 if all(ok.values()) else 1)
