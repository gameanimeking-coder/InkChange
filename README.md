<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="app/look/logo_dark.png"><img src="app/look/logo_light.png" alt="InkChange" width="360"></picture></p>

<p align="center"><b>Translates manga on your own PC. Drop a book in, click Translate, sit back.</b><br>
Ink, because most manga is drawn with it. Change, because the words are changed into another language.</p>

<p align="center"><a href="https://github.com/gameanimeking-coder/InkChange/releases/latest"><b>Download for Windows</b></a> · free and open source · offline, no account, no limits</p>

| Before | After |
|---|---|
| ![A Japanese manga page about a cat](docs/page/cat_before.png) | ![The same page in English](docs/page/cat_after.png) |

<sub>Straight from the app, not touched up, but a kind example. The page was drawn by code and is easier than a real one. The first sentence was reworded, because a stray mark stayed under the first version (repaired since 1.0.4). A second page came out worse at first: [see below](#what-still-goes-wrong).</sub>

## Download

| | For whom |
|---|---|
| **InkChange.Setup.exe** (1.3 GB) | Installs the app, with shortcuts if you like. Tick the box and it fetches the translator too. |
| **InkChange.Portable.zip** (1.4 GB) | Unpack it anywhere and open `InkChange.bat`. Nothing is installed. |

- Windows may say "Windows protected your PC", because the app is not signed (a signature costs money every year). Click **More info**, then **Run anyway**. The SHA-256 of both files stands beside the download.
- The built-in translator is one more download, once. You choose which: Gemma 4 E4B (5.4 GB) or Qwen3.5 4B (3.5 GB). The setup asks, the zip version asks at its first start; the other one can be added later under Options, Translator, and you switch between them there. After that no internet is needed.
- It needs Windows 10 or 11 and a graphics card with Vulkan: AMD, NVIDIA or Intel. It has been tried on one PC so far, with a Radeon RX 6800 XT. If it does not run on yours, please [open an issue](https://github.com/gameanimeking-coder/InkChange/issues).
- **Memory:** at the first start the app looks at your PC and suggests how much it may use; you can change both under Options, Speed. The smallest setting is 2 GB of graphics memory and 2 GB of RAM: one part at a time is loaded. We measured each part on a PC with 32 GB; on one that really has so little it has not been tried, and with an old hard disk it will be slow.
- **Updates take seconds.** The app tells you when there is a new version and fetches only the files that changed.

## What it does

- Takes folders, zip and cbz files or single pictures, several books at once.
- Reads the **whole book first**, remembers its names and words, and only then translates.
- Takes the Japanese out, repairs the drawing under it, and letters the new words into the bubbles.
- Finds the names of websites stamped on the pages and removes them. A few tiny dots can be left.
- Pause, change an option, go on. Fix any wording by hand.
- Uses its own AI on your PC, or one you choose: OpenAI, Claude, Gemini, DeepSeek, LM Studio, Ollama and others.
- Seven themes, light and dark; it follows the scaling of Windows.

| Drop a book in | Sit back |
|---|---|
| ![The start window: Drop Your Manga Here](docs/page/window_start.png) | ![A running translation with bar, time left, Pause and Stop](docs/page/window_running.png) |
| **Compare the pages** | **The same in a light theme** |
| ![Original and translation side by side](docs/page/window_pages.png) | ![The same window in light colours](docs/page/window_light.png) |

Everything else is in Options, out of the way until you want it:

![The options for the lettering](docs/page/window_options.png)

## What we built ourselves

About 42,000 lines of Python, tests included. No PyTorch, no CUDA, no ROCm: all models run through Vulkan.

| Part | What it does |
|---|---|
| **InkChange Engine** | Runs the book from the first look to the finished page. Its memory of the book never reaches the next one. |
| **InkChange Lines** | Finds the panels, the speech bubbles and the text with straight lines. Panels and bubbles are plain code without a trained model; for the text it asks QIC. |
| **QIC** ("Qwen Ink Change") | Our judge. It sees where writing stands on a page and tells letters from drawing. Built on [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), whose weights are unchanged: we cut its word list to what our questions need and trained small judges of our own on top. |
| **InkChange Cutter** | Tells for every point of a page whether it belongs to a letter. That finds text on nets, dots and speed lines, where letters and drawing run together. A small model of our own, trained from nothing on pages made by our own code. |
| **InkChange Eraser** | Fills paper and soft shading where the Japanese stood, with the same straight lines. Artwork behind the text is still redrawn by LaMa. |
| **InkChange Lettering** | Fits the words into the real outline of a bubble, not into a box: splits, stacked letters, hearts, two texts in one bubble. |
| **InkChange Clean** | Lays all pages of a book over each other. What is there every time is the website's stamp, to the pixel. |
| **InkChange Font** | Our own comic font in four widths, Latin and Russian. Drawn by code. |
| **Window, installer, updater** | Made for people who just want to read. The rest is in Options. |

The models that read, redraw artwork and translate, and the one QIC is built on, were made by others. Since 2.1 the reader and the painter are ones we trained further ourselves, on lettering and drawings made by our own code, not on anyone's manga. All of them, with their licences, are in [THIRD-PARTY.md](THIRD-PARTY.md). Thank you.

### InkChange Lines

Put a point anywhere on the page and draw a straight line from it. It goes on until it meets something. Note the place, go on or bounce off like a ball, and do it again from thousands of points. Lines that run free from one edge of the page to the other lie outside the panels. A closed room is a place the lines can not leave. Whether it is a bubble is then measured: how round its outline is, how clean its paper, whether letters stand in it.

The idea came from watching how a page is built, not from a paper. Lines like these are well known in other fields, though, and these are the closest relatives we found:

- *Starburst* ([Li, Winfield, Parkhurst, 2005](https://ieeexplore.ieee.org/document/1565386)) sends rays out from a point to find the edge of the pupil in eye tracking, and starts again from what it hit.
- *Ray features* ([Smith, Carleton, Lepetit, 2009](https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/SmithICCV09Detection.pdf)) measure how far it is to the nearest edge in each direction, to find cells under a microscope.
- *A Robust Panel Extraction Method for Manga* ([Pang, Cao, Lau, Chan, 2014](https://www.cs.cityu.edu.hk/~rynson/papers/mm14a.pdf)) splits a manga page into panels along lines. We learned from it.

## What still goes wrong

This is version 2.2, made by one person with AI coding assistants, and tried on one PC. Expect faults. These are the ones we know:

- **Crowded pages.** In books full of tiny bubbles about **one text in four** still has some flaw by our strict check: letters too small, too close to a line, or over the drawing. In a book with normal bubbles it is about one in twelve.
- **Invented sentences.** The reading AI can not say "there is nothing here". Shown a blank sheet, it answers with a sentence and is 83% sure of it. Up to version 1.0.2 a dotted wall could be taken for a bubble, and then a sentence stood where the artist wrote none:

| Before | Up to 1.0.2: "NOW THAT YOU MENTION IT," comes from nowhere |
|---|---|
| ![A black cat on a dotted background](docs/page/fault_before.png) | ![The same with an invented sentence left of the cat](docs/page/fault_after.png) |

  Since 1.0.3 the app counts what is really on the paper before it believes the reader: letters are uneven strokes, a printed pattern is an even grid. That wall now stays as it was drawn. Another kind of drawing may still fool it.
- **Nicks and stray marks.** The outline of a bubble can lose a few pixels. The one above the "BUT" in the same picture is repaired since 1.0.4; pointed folds and spikes of the line can still suffer. A stroke of the letter ふ used to be taken for a heart and stayed in the bubble; that is repaired since 1.0.4 as well.
- **Very small and sketched bubbles.** Since our own code finds the bubbles, some very small ones are missed, mostly when a letter touches the line, and some whose line has wide gaps. A tiny sound can then stay Japanese, or the English crosses the line. Now and then a face or a frame is taken for a bubble.
- **Repairs you can see.** Strong dotted grey under a text can come out too dark or a little soft.
- **Sounds** drawn into the artwork stay Japanese. That is on purpose, but it means a page is not fully translated.
- **The translation itself.** The built-in AI is small. It gets jokes, and who is speaking, wrong. Do not take it for a professional translation. A big AI of your choice does better, but costs money and sends the text to its maker.
- **Magazine pages.** Advertisements, contents and prize pages with print in all directions come out badly. Letters with a glow on top of busy artwork can leave a trace.
- **Panels.** On pages without clear frames the reading order can be wrong.
- **NVIDIA and Intel cards:** the app is made for them, but it has **never run on a real one**. We only made our AMD card act weaker: no half precision, like the GTX 10 series, and memory blocks of 1 GB, like Intel chips. That worked. If you have such a card, please [tell us](https://github.com/gameanimeking-coder/InkChange/issues) how it goes, also when it works. Options, About, **Copy the Details** gives you what to paste.
- **Not tried:** Windows 10, and every manga that is not one of our four test books or the magazine below.

- **Text outside the bubbles.** Since 2.0 our own code finds the text. In bubbles it is about as good as the model before; outside them it misses some, mostly ornate lettering, words drawn large into the picture, slanting columns and tiny print on dots (numbers below). What is missed stays Japanese.

**The plan:** replace the borrowed parts with our own code, one after the other. Panels, speech bubbles, the text finder and a part of the eraser are done. The reader and the painter for artwork started from other people's models, and we trained them further. The translator is still as others made it. Next, in 2.5, it is to be told much more about the page: so far it sees one page's lines without knowing who speaks. Most of the small lettering is a fault in our own code, and ours to fix. This is a plan, not a promise.

If a page comes out badly, [tell us](https://github.com/gameanimeking-coder/InkChange/issues). Say which page, but please do not upload whole books.

## Numbers

Please read these with care. They come from **our own tests with our own checking program**, on four books by four artists (462 pages) that we also used while building the app. They are good for comparing two versions of InkChange. They are no independent test, they say nothing about other translators, and on your manga the result may be worse. The books are not part of this project.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_finder_dark.svg"><img src="docs/page/chart_finder_light.svg" alt="Lines of text our own finder finds: 98 percent in speech bubbles, 87 percent outside them"></picture>

New in 2.0. The list was made with the trained finder it replaced, so a line that one missed is not in it.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_eraser_dark.svg"><img src="docs/page/chart_eraser_light.svg" alt="Distance from the real artwork, ours with LaMa against LaMa alone: plain paper 0.3 and 1.5, soft shading 1.0 and 1.8, a few lines 4.2 and 4.4, dots 14.8 and 14.8, dense drawing 19.5 and 19.5"></picture>

New in 2.0. Letters were written over artwork without text and erased again. On dots and dense drawing LaMa does all the work, so nothing changes there.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_reader_dark.svg"><img src="docs/page/chart_reader_light.svg" alt="Letters read wrong out of 100, trained further and as it came: clean print 1.0 and 3.0, small print 1.2 and 3.6, tilted 0.6 and 5.8, on dots 0.2 and 8.6, numbers across a column 0.6 and 4.0, hollow letters 4.3 and 20.1, all twelve kinds 1.0 and 5.2"></picture>

New in 2.1. The reader is still Baberu OCR; we trained it further and mixed the result half and half with the original. On real pages the gain is much smaller than here: on four books it read 22 of 941 pieces differently where the old one had been sure. In the two books we looked at piece by piece most were corrections, a few were new mistakes.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_painter_dark.svg"><img src="docs/page/chart_painter_light.svg" alt="Distance from the real artwork, trained further and as it came: plain paper 0.7 and 0.9, soft shading 0.7 and 1.1, a few lines 3.0 and 3.7, dots 11.7 and 13.2, dense drawing 16.3 and 17.6"></picture>

New in 2.1. The painter is still LaMa; we trained it further on drawings made by our own code. It is closer to the real drawing in all five kinds, but dense artwork is still a guess you can see.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_speed_dark.svg"><img src="docs/page/chart_speed_light.svg" alt="Seconds a page for erasing and lettering: 12 ordinary pages 7.1 now and 9.7 before, 19 pages 16 of them with a hidden error 6.8 now and 62.1 before"></picture>

New in 2.1. The large bar was our own fault: on 16 of 422 pages the search for speech bubbles failed without a word and was tried again for every text. Do not expect that gain on your books; the first row is nearer to it. The whole magazine took 3 hours and 5 minutes before these repairs, without any time for a real translator. It has not been run as a whole since.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_lines_dark.svg"><img src="docs/page/chart_lines_light.svg" alt="InkChange Lines against a trained model: erasing 99.4 and 99.5, 99.6 and 99.6, 97.7 and 97.4 percent; lettering 75.7 and 76.1, 91.9 and 92.1, 74.6 and 74.5 percent"></picture>

This is a draw, not a win. Our plain code took the place of one trained model, the one for panels, whose licence did not fit a free app. It does as well, never more than 0.4 points apart. Since then it has replaced the two trained bubble models as well (table below). The trained text finder was replaced in 2.0. Reading, redrawing artwork and translating are done by trained models that others made; the first two we have trained further since. Books 1 and 3 have tiny, crowded bubbles; that is where the lettering is weakest.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_better_dark.svg"><img src="docs/page/chart_better_light.svg" alt="Bubble outlines within one pixel: 26 to 30 percent before, 94 to 96 now. Fine detail kept: 62 to 88, 65 to 88 and 58 to 87 percent"></picture>

"Before" is our own older version, not another program. Outlines: 24 pages of two books. Fine detail: nine pages, holes cut into artwork without text, compared with the real artwork.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_time_dark.svg"><img src="docs/page/chart_time_light.svg" alt="Version 2.0, short runs with all loading: 20 seconds a page for six normal pages, 32 for four crowded ones"></picture>

Version 1.0 took 13.5 and 23.6 seconds a page, but over whole books, so the two can not be compared directly. A whole book has not been timed with 2.0 yet.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/page/chart_again_dark.svg"><img src="docs/page/chart_again_light.svg" alt="Six pages: 120 seconds the first time, 61 the second"></picture>

| Also measured | |
|---|---|
| New in 2.1: a weekly magazine of 422 pages by many artists, never used for building before, with a stand-in for the translator | 3632 texts and 2287 speech bubbles found. By our count about 35 texts were lost or spoilt in that first run; more bubbles than that had not been seen at all on the 16 pages with the hidden error, 121 are found there now. The causes are repaired and 35 pages were run again. The other pages were not, so there will be faults we have not seen |
| New in 2.1: RAM of the built-in translator over a whole book, 139 pages, 796 lines | at most 0.37 GB instead of 3.7. The rest was only lent from the disk, and the app gives it back now |
| Whole book of 188 pages drawn again from nothing but the lines | 181 pages at least 99.5% the same |
| Website stamps in that book | both stamps found on all pages; no false alarm in the three books without stamps. It is the only book with stamps we have tried |
| Speech bubbles, our code against the trained model it replaced. 14 pages kept sealed until it was finished, 84 bubbles, sorted by eye | our code finds 82 and calls 7 other places a bubble; the trained model found 80, with 6 wrong. Not quite a fair race: the list was made from closed rooms our own lines had found, so bubbles without a closed outline are missing from it. Very small bubbles, 30 to 50 pixels wide, are where our code still misses some that the old models found |
| New in 2.2: whole texts read right with the letter cutter and without it. 40 hard pages drawn by our own code, 451 texts, none of the pages used for training | 403 with it, 376 without. Outside the bubbles 270 and 243 of 318; in bubbles all 133 both times. Repairs after that brought more on the pages tried, but not all 40 were run again. On 48 pages of two real books the gain was small: 34 pages kept exactly the same texts |
| Text lines found by our finder. 24 pages of four books, six each, drawn by lot and kept sealed until it was finished | in bubbles 297 of 303 lines, outside them 74 of 85. Counted against what the finder we replaced had found and the reader could read, so a line that one missed is not in the list |
| Letters erased from clean artwork, 146 places, compared with the real artwork | on plain paper our eraser is off by 0.3 grey steps, LaMa by 1.5; on soft shading 1.0 against 1.8. On dots, lines and dense drawing LaMa does the work: 14.8, 4.2 and 19.5 |
| Meaning of the built-in AI, 151 lines | about 96% right, judged by another AI, not by a translator |
| Checks before every release | more than 1,000 small automatic ones. They catch what broke before, not what nobody has thought of |

## Building it

[docs/DEVELOPERS.txt](docs/DEVELOPERS.txt) explains the code. The models and Python are not in this repository but in the portable zip: unpack that and put the code over it. `Tools\Make Installer.bat` and `Tools\Make Portable Version.bat` make the packages, `python selftest.py` in `app` checks everything.

## Licence

[GNU AGPL 3.0](LICENSE). The font is under the SIL Open Font License 1.1. Please translate only what you are allowed to, and buy the books you love.
