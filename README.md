# Banneker Almanac OCR

Turning scanned pages of Benjamin Banneker's 1793 almanac into text with Microsoft's
[TrOCR](https://huggingface.co/docs/transformers/model_doc/trocr), checked against the
Smithsonian volunteers' typed transcriptions.

**Findings page:** https://arzen07.github.io/banneker-almanac-ocr/

| Method | What it does | Character error | Word error |
|---|---|---|---|
| `page` | Original notebook: whole page shrunk to 384×384, TrOCR trained on 37 pages | 83.1% | 105.9% |
| `lines` | Cut the page into lines, ready-made TrOCR reads each line | 32.9% | 64.6% |
| `tuned` | Same, but TrOCR trained a bit more on ~400 lines of this almanac | **22.5%** | **38.6%** |

Scores are on 5 test pages the models never saw. Lower is better.

## Run it

You need Python 3.12. Works on a Mac, an NVIDIA GPU, or a normal CPU (slower).

```bash
git clone https://github.com/arzen07/banneker-almanac-ocr.git
cd banneker-almanac-ocr
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ocr.py download     # get the trained models (about 1.4 GB)
python app.py              # then open http://127.0.0.1:7860
```

The app has two tabs:

* **Results**: scores for each method, a chart per test page, and the text side by side.
* **Try it**: pick a method and a page, or upload your own scan, and press Transcribe.
  Paste the real text to see the error rate.

The `lines` method needs no download from us. The first time, it gets the ready-made
TrOCR model (about 1.3 GB) from Hugging Face by itself.

## Test and retrain

```bash
python ocr.py evaluate tuned --images hd    # score a method on the 5 test pages (~10 min)
python ocr.py report                        # rebuild the findings page (docs/index.html)

python ocr.py train --limit 4 --epochs 1    # quick check that training works
python ocr.py train                         # page method, 30 epochs (~1 h on an M4 Mac)
python ocr.py label                         # make the line labels in data/lines/ (~45 min)
python ocr.py train tuned                   # line model, 5 epochs (~20 min on an M4 Mac)
```

`--images` picks the copy of the book (`scan` or `hd`). `--limit N` uses only N pages for a quick run.

## Files

```
ocr.py             everything: data, methods, training, scoring, findings page
app.py             the web app
requirements.txt
data/
  transcriptions.xlsx    typed text of each page (Smithsonian Transcription Center)
  images/                pg1–pg47, Smithsonian scans, ~400 px wide
  images_hd/             42 of the same pages, Internet Archive, 2000 px wide
  lines/                 line images and labels.csv used to train `tuned`
results/           what each method wrote on the test pages, with scores
docs/              the findings page
models/            trained models (downloaded, not in git)
```

## Data

* **Transcriptions and `images/`**: the Smithsonian's copy (National Museum of African American
  History and Culture, object 2014.63.31), typed by volunteers of the
  [Smithsonian Transcription Center](https://transcription.si.edu/). No known copyright restrictions.
* **`images_hd/`**: a second copy of the same 1793 book from the
  [Internet Archive](https://archive.org/details/bannekersalmanac00bann) (public domain).
  Same print, so the same transcriptions work. Pages were matched by hand:
  ia01–ia37 → pg1–pg37, ia40 → pg38, ia41 → pg39, ia42 → pg40, ia43 → pg43, ia44 → pg42.

Both copies use the same split: 37 train, 5 validation, 5 test pages (seed 42).

## How it works

**Cutting lines.** Find the ink by comparing each pixel with its area (so stains don't count),
straighten the page, find the line spacing, and cut between lines.

**Line labels.** The transcriptions are per page, not per line. So the ready-made model reads
each line, we find that reading in the page's text, and keep the real text as the label
if it is close enough. Test pages are never used.

**Scoring.** Table lines, spaces and notes like `[Sun symbol]` are ignored.

## What we fixed from the original notebook

* The decoder start token was 0; the model expects 2.
* It ran slow text generation every epoch just to get the loss.
* Errors were hidden, and missing images became blank pages.
* The loss chart mixed up epochs.
* Accuracy was never measured. Now we report character and word error rates.
