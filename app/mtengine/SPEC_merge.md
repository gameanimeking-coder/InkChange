# Spec: grouping reading units into speech regions (clean-room, written by Astra 2026-12-21)

Behaviour of the reference engine, to reproduce in `mtengine/merge.py` (our own code).

## Merge
- Link every pair of units with `group.can_join(a, b, aspect_tol=1.3, size_tol=2, char_gap=1.0, char_gap2=3.0)`; components in first-seen order; each component through `group.split(...)`; groups concatenated in that order.
- Colours computed BEFORE sorting: each channel mean over the group's units, rounded (ties to even).
- Direction: `group.majority(..., break_ties_by_shape=True)`; sort h by centroid y ascending, v by centroid x descending (stable).
- Region fields: lines = unit pts in sorted order; texts = unit texts in that order; font_size = int(min unit font_size) then round(); angle = mean(unit angles) in degrees − 90, set to 0 if |angle| < 3; prob = exp(sum(log(p)*area)/area of ALL input units) (quirk); _mt_prob = exp(sum(log(max(p,1e-6))*area)/max(block area,1)).
- text: first string; each next string joined directly if the last char of the text so far OR first char of next is in U+3000–U+9FFF, else with one ASCII space. (Only if first string non-empty.)
- direction/vertical: target_lang preset first (ENG -> 'h'!; CHS/CHT 'auto'); else largest-area line's aabb w/h < 1 -> 'v' else 'h'. NOTE: the engine sets region.target_lang = config target (ENG) during translation, so by typesetting time regions read as horizontal.

## Filters after merge (in order)
1. skip_lang filter only if configured (we don't use it).
2. strip text; bracket repair: pairs () （） [] 【】 {} 〔〕 〈〉 「」 "" ＂＂ '' “” 《》 『』 〝〞 ﹁﹂ ﹃﹄ ⸂⸃ ⸄⸅ ⸉⸊ ⸌⸍ ⸜⸝ ⸠⸡ ‹› «» ＜＞ <> . Pass 1: stack of opener positions; any closer pops any opener; closers on empty stack and leftover openers are deleted. Pass 2: skip deleted; push openers; on closer pop and replace a mismatched closer with the expected one. Openers take precedence (symmetric quotes act as openers).
3. strip again. Reject if len < min_text_length (0), or not is_valuable_text (needs >=1 char that is not punctuation, control, whitespace or digit), or (not no_text_lang_skip and source lang == target lang).
4. Sort: sort_regions(right_to_left=True, image): panels (Kumiko-style detector, boxes x,y,w,h) ordered in rows (stable by top; row tolerance max(10, 0.3*mean panel height); within row by left, descending for RTL); region assigned to first panel containing its centre else nearest panel; within panel "smart sort": if std(cx) > std(cy): sort cx descending, split when gap > 20, each group by cy ascending; else sort cy ascending, split when gap > 15, each group by cx descending. Any failure -> simple sort (insertion by y-overlap, RTL).

## Still to spec
- Panel detector internals (upstream uses Kumiko). Plan: write our own panel detector, compare.
