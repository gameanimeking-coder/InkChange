"""
mt_trouble.py  -  no error without a word
=========================================
Many steps go on without their result when something in them fails: a page with one odd spot is still worth having. But
they said nothing, and on 16 of 422 pages the search for speech bubbles had failed unseen; what followed looked like
twelve different faults (2026-12-28). So every such place calls note() now: it is said once for each kind, with the page
and the line, and counted. summary() is said at the end of a run.
"""
from __future__ import annotations

import collections
import os
import sys

PAGE = ""                                            # the page in work, set by the engine
SEEN = collections.Counter()                         # (file, line, kind of error) -> how often
WHERE = {}                                           # the same -> the page it was first seen on


def note():
    """Called first in an `except`. Never fails itself."""
    try:
        kind, error, trace = sys.exc_info()
        if kind is None:
            return
        while trace.tb_next is not None:
            trace = trace.tb_next
        at = os.path.basename(trace.tb_frame.f_code.co_filename)
        key = (at, trace.tb_lineno, kind.__name__)
        SEEN[key] += 1
        if SEEN[key] == 1:
            WHERE[key] = PAGE
            text = "[trouble] a step failed%s and was left out: %s in %s, line %d, %s: %s" % (
                " on page %s" % PAGE if PAGE else "", trace.tb_frame.f_code.co_name, at, key[1], key[2], str(error)[:110])
            out = getattr(sys.stdout, "encoding", None) or "ascii"
            print(text.encode(out, "replace").decode(out, "replace"), flush=True)
    except Exception:                                # noqa: BLE001
        pass


def summary():
    """One sentence for the end of a run"""
    if not SEEN:
        return "No step failed."
    worst = SEEN.most_common(3)
    return "%d times a step failed and was left out (%d kinds; most often %s)." % (
        sum(SEEN.values()), len(SEEN), "; ".join("%s line %d, %d times" % (k[0], k[1], n) for k, n in worst))


def clear():
    SEEN.clear()
    WHERE.clear()
