Our own comic lettering font, drawn from pen strokes. Nothing is taken from another font.
  glyphs_latin.py, glyphs_more.py   the strokes of every letter
  make_font.py                      turns them into ink and a .ttf (needs: pip install fonttools)
  python make_font.py ..\..\fonts\InkChange-Regular.ttf --slant 4 --wobble .016 --stroke .176
  python make_font.py ..\..\fonts\InkChange-Narrow.ttf --style Narrow --width .86 --slant 4 --wobble .016 --stroke .172
  python make_font.py ..\..\fonts\InkChange-Slim.ttf --style Slim --width .54 --slant 4 --wobble .016 --stroke .15   (used by itself for texts that would be too small)
  python make_font.py ..\..\fonts\InkChange-Tall.ttf --style Tall --width .36 --slant 4 --wobble .016 --stroke .108 --side .052   (used by itself where the slim letters are still too small)
Compare in real bubbles: app\parity\fonts.py. The name was Inkbubble until 2026-12-26.
