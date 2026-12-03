"""OCR for Banneker's Almanack (1793): data, methods, training, evaluation and report.

Three methods, all built on Microsoft's TrOCR:
  page  - the original notebook: the whole page is squeezed into one 384x384 image
          and TrOCR is fine-tuned to write the full page transcription.
  lines - the improvement: the page is split into text lines and the pretrained
          TrOCR reads each line separately, which is what it was built for.
  tuned - the line method with TrOCR fine-tuned on line images of the training pages.

Usage:
    python ocr.py download                                       fetch the trained models
    python ocr.py train [page|tuned] [--epochs N] [--limit N]    fine-tune a method
    python ocr.py label [--images hd] [--limit N]                make line labels for `tuned`
    python ocr.py evaluate page|lines|tuned [--images hd]       score a method on the test pages
    python ocr.py report                                         write docs/index.html (findings page)
"""

import argparse
import base64
import html
import io
import re
import time
from pathlib import Path

import jiwer
import matplotlib
import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor,
                          VisionEncoderDecoderModel)
from transformers.models.trocr.modeling_trocr import TrOCRSinusoidalPositionalEmbedding

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set before import)

ROOT = Path(__file__).resolve().parent
SPREADSHEET = ROOT / "data" / "transcriptions.xlsx"
IMAGE_SETS = {"scan": ROOT / "data" / "images",        # Smithsonian copy, ~400 px wide
              "hd": ROOT / "data" / "images_hd"}       # Internet Archive copy, 2000 px wide
LINE_DATA_DIR = ROOT / "data" / "lines"       # line images + labels made by `label`
PAGE_MODEL_DIR = ROOT / "models" / "page"      # trained models used by the app and evaluate
TUNED_MODEL_DIR = ROOT / "models" / "tuned"
RUNS_DIR = ROOT / "checkpoints"                # temporary training checkpoints
# The trained models are too big for git; they are attached to a GitHub release
MODELS_URL = "https://github.com/arzen07/banneker-almanac-ocr/releases/download/models-v1"
RESULTS_DIR = ROOT / "results"
REPORT_FILE = ROOT / "docs" / "index.html"      # findings page, served by GitHub Pages

BASE_MODEL = "microsoft/trocr-base-printed"   # the notebook's model (fine-tuned on receipts)
LINE_MODEL = "microsoft/trocr-base-stage1"    # line method: TrOCR before receipt fine-tuning
MAX_TOKENS = 510          # TrOCR decoder limit (512 positions minus start/end)
SEED = 42
DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data

def load_pages(images: str = "scan") -> pd.DataFrame:
    """Pages with id, image path, transcription and train/val/test split.

    The split is always made over all 47 transcriptions, so a page keeps its split
    in every image set. Pages missing from a set are then left out."""
    sheet = pd.read_excel(SPREADSHEET)
    # The sheet stores Colab paths ("/content/drive/.../pg1.png"); match by page id,
    # so a folder may hold pg1.png or pg1.jpg
    ids = sheet["Image Path"].map(lambda p: Path(str(p)).stem)
    folder = IMAGE_SETS[images]
    pages = pd.DataFrame({"id": ids,
                          "image": ids.map(lambda i: str(next(folder.glob(f"{i}.*"), ""))),
                          "text": sheet["Transcription"].astype(str).str.strip()})
    # Same 80/10/10 split and seed as the original notebook
    train, rest = train_test_split(pages, test_size=0.2, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)
    pages = pd.concat([train.assign(split="train"), val.assign(split="val"),
                       test.assign(split="test")])
    return pages[pages.image != ""].reset_index(drop=True)


def load_image(path) -> Image.Image:
    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------- scoring

def normalize(text: str, notes: bool = False) -> str:
    """Ignore transcription conventions that are not on the page: markdown table
    pipes/rules, brackets and whitespace differences. With notes=True, also drop
    the transcribers' bracketed notes like "[Sun symbol]" (references only: in OCR
    output a "[" is usually the page border, and must not swallow real text)."""
    if notes:
        text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"-{3,}|[|\[\]]", " ", text)
    return " ".join(text.split())


def score(reference: str, prediction: str) -> dict:
    """Character and word error rate: 0 = perfect, 1 = everything wrong."""
    ref, hyp = normalize(reference, notes=True), normalize(prediction)
    return {"cer": jiwer.cer(ref, hyp), "wer": jiwer.wer(ref, hyp)}


# ---------------------------------------------------------------- model

def load_model(source: str = BASE_MODEL):
    """TrOCR processor + model, with the decoder settings the checkpoint leaves unset."""
    processor = TrOCRProcessor.from_pretrained(source)
    # Saved models are stored in half precision; compute in full precision
    model = VisionEncoderDecoderModel.from_pretrained(source, dtype=torch.float32)
    # Some TrOCR checkpoints use fixed sine/cosine position encodings, which this
    # transformers version leaves empty when loading; rebuild them
    for module in model.modules():
        if isinstance(module, TrOCRSinusoidalPositionalEmbedding) and module.weights.is_meta:
            module.weights = module.get_embedding(module.weights.shape[0], module.embedding_dim,
                                                  module.padding_idx).to(DEVICE)
    model = model.to(DEVICE)
    # Use the decoder's own start token (2). The notebook used the tokenizer's
    # <s> token (0) here, which the checkpoints were not trained with.
    tok = processor.tokenizer
    start = model.config.decoder.decoder_start_token_id
    model.config.decoder_start_token_id = start
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id
    model.generation_config.update(decoder_start_token_id=start,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.sep_token_id)
    return processor, model.eval()


def generate(processor, model, images, max_tokens, **options) -> list[str]:
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(DEVICE)
    with torch.no_grad():
        ids = model.generate(pixels, max_length=max_tokens, num_beams=4, **options)
    return [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]


def save_trained(trainer, processor, folder: Path):
    """Keep the best model in half precision (half the size, same readings) and its loss history."""
    trainer.model.half().save_pretrained(folder)
    processor.save_pretrained(folder)
    pd.DataFrame(trainer.state.log_history).to_csv(folder / "history.csv", index=False)
    print(f"Saved to {folder.relative_to(ROOT)}")


# ---------------------------------------------------------------- method 1: whole page (original)

class PageDataset(Dataset):
    """Page image -> pixel values, transcription -> label token ids."""

    def __init__(self, pages, processor):
        self.pages, self.processor = pages.reset_index(drop=True), processor

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        page = self.pages.loc[i]
        pixels = self.processor(images=load_image(page.image), return_tensors="pt").pixel_values[0]
        labels = self.processor.tokenizer(page.text, max_length=MAX_TOKENS, truncation=True,
                                          padding="max_length", return_tensors="pt").input_ids[0]
        labels[labels == self.processor.tokenizer.pad_token_id] = -100  # padding is not scored
        return {"pixel_values": pixels, "labels": labels}


def train_page_model(epochs: int, limit: int | None):
    """Fine-tune TrOCR on whole pages with the notebook's settings; keep the best epoch."""
    pages = load_pages()
    train, val = pages[pages.split == "train"], pages[pages.split == "val"]
    if limit:
        train, val = train.head(limit), val.head(max(1, limit // 4))
    processor, model = load_model()
    args = Seq2SeqTrainingArguments(
        output_dir=str(RUNS_DIR / "page"),
        # Notebook used batch size 2. Batch 1 x 2 accumulated steps updates on the
        # same 2 pages but holds only one in memory; checkpointing saves more memory.
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        per_device_eval_batch_size=1, gradient_checkpointing=True,
        num_train_epochs=epochs, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=10, report_to="none", seed=SEED,
    )
    trainer = Seq2SeqTrainer(model=model, args=args,
                             train_dataset=PageDataset(train, processor),
                             eval_dataset=PageDataset(val, processor))
    trainer.train()
    save_trained(trainer, processor, PAGE_MODEL_DIR)


# ---------------------------------------------------------------- method 2: line by line (improved)

def ink_mask(image: Image.Image) -> np.ndarray:
    """True for dark (ink) pixels. Each pixel is compared with its neighbourhood, so
    stains and uneven lighting on photographed pages are not mistaken for ink."""
    gray = image.convert("L")
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(max(5, gray.height // 40))), dtype=np.float32)
    return np.asarray(gray, dtype=np.float32) < 0.8 * local


SCAN_HEIGHT = 650   # line finding works at the original scan size; larger pages are measured shrunk


def shrink(image: Image.Image) -> tuple[Image.Image, float]:
    """Copy of the page at scan size, and the scale factor used."""
    scale = min(1.0, SCAN_HEIGHT / image.height)
    return image.resize((round(image.width * scale), round(image.height * scale))), scale


def deskew(image: Image.Image) -> Image.Image:
    """Rotate the page so text lines are horizontal. The best angle is the one where
    ink is most concentrated in some rows (lines) and absent in others (gaps)."""
    ink = Image.fromarray(ink_mask(shrink(image)[0]))
    angles = np.arange(-3, 3.01, 0.25)
    sharpness = [np.asarray(ink.rotate(a, resample=Image.Resampling.BILINEAR)).mean(axis=1).var()
                 for a in angles]
    best = float(angles[int(np.argmax(sharpness))])
    return image.rotate(best, resample=Image.Resampling.BICUBIC, fillcolor="white")


def split_lines(image: Image.Image) -> list[Image.Image]:
    """Cut a page into text-line strips.

    Lines in these scans touch each other, so there are no clean blank rows between
    them. Instead we measure the ink in each pixel row, estimate the line spacing
    from how that pattern repeats, and cut at the lightest row near each expected
    line boundary.
    """
    image = deskew(image)
    small, scale = shrink(image)
    ink = ink_mask(small)
    profile = np.convolve(ink.mean(axis=1), np.ones(3) / 3, mode="same")

    # Line spacing = the first shift (8-40 px) at which the ink pattern repeats itself
    centered = profile - profile.mean()
    match = [np.dot(centered[:-lag], centered[lag:]) for lag in range(7, 42)]
    peaks = [i + 7 for i in range(1, len(match) - 1) if match[i - 1] < match[i] >= match[i + 1]]
    pitch = peaks[0] if peaks else 14

    text_rows = np.flatnonzero(profile > 0.1 * profile.max())
    top, bottom = text_rows[0], text_rows[-1]
    cuts = [top]
    while cuts[-1] + 1.4 * pitch < bottom:                  # next cut: lightest row ~1 line down
        lo, hi = int(cuts[-1] + 0.6 * pitch), int(cuts[-1] + 1.4 * pitch)
        cuts.append(lo + int(np.argmin(profile[lo:hi])))
    cuts.append(bottom)

    # Skip near-empty strips (margins, ruled lines): TrOCR invents text on blank input
    spans = list(zip(cuts[:-1], cuts[1:]))
    ink_per_span = [profile[a:b].mean() for a, b in spans]
    keep = [s for s, amount in zip(spans, ink_per_span) if amount > 0.3 * np.median(ink_per_span)]

    pad = 2   # rows are measured on the small copy, then cut from the full-size page
    return [image.crop((0, max(0, int((a - pad) / scale)), image.width,
                        min(image.height, int((b + pad) / scale)))) for a, b in keep]


def is_text(line: str) -> bool:
    """Keep lines that are mostly letters/digits; drop pure punctuation noise."""
    return sum(c.isalnum() for c in line) >= 0.4 * len(line.replace(" ", "")) > 0


def read_lines(processor, model, lines: list[Image.Image]) -> list[str]:
    """Read line images, 16 at a time."""
    text = []
    for i in range(0, len(lines), 16):
        # A line holds at most ~60 characters; blocking repeated 3-token runs
        # stops endless ":::::" output on table rules and dotted lines
        text += generate(processor, model, lines[i:i + 16], max_tokens=48, no_repeat_ngram_size=3)
    return text


# ---------------------------------------------------------------- method 3: fine-tuned lines

def match_lines(predictions: list[str], reference: str, max_cer: float = 0.3) -> list[tuple]:
    """Pair line images with their text in the page transcription.

    The transcription is per page and its line breaks often differ from the print,
    so we let the pretrained model read each line and search for that reading in
    the page text, moving forward through the page as lines are found. A pair is
    kept only if the reading is already close (CER <= max_cer) and about as long as
    the text found; the label is the transcription's text, not the model's.
    Returns (line index, reference text, CER) tuples.
    """
    ref = normalize(reference, notes=True)
    letters = lambda t: sum(c.isalnum() for c in t)
    pairs, pos = [], 0
    for i, prediction in enumerate(predictions):
        prediction = normalize(prediction)
        if len(prediction) < 12 or not is_text(prediction):
            continue
        start = max(0, pos - 40)                         # search a little behind and ahead
        found = fuzz.partial_ratio_alignment(prediction, ref[start:pos + 8 * len(prediction) + 200])
        if found is None:
            continue
        a, b = start + found.dest_start, start + found.dest_end
        while a > 0 and ref[a - 1] != " ":               # widen to whole words
            a -= 1
        while b < len(ref) and ref[b] != " ":
            b += 1
        label = ref[a:b].strip()
        cer = jiwer.cer(label, prediction)
        if cer <= max_cer and 0.85 <= letters(label) / max(1, letters(prediction)) <= 1.15:
            pairs.append((i, label, round(cer, 3)))
            pos = b
    return pairs


def build_line_data(images: str = "hd", limit: int | None = None):
    """Cut training and validation pages into lines and label them (test pages are never used).
    Pages already labelled are skipped, so an interrupted run can be resumed."""
    LINE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    labels_file = LINE_DATA_DIR / "labels.csv"
    done = pd.read_csv(labels_file) if labels_file.exists() else pd.DataFrame(columns=["page"])
    pages = load_pages(images).query("split != 'test'")
    pages = pages[~pages.id.isin(done.page)].head(limit)
    processor, model = load_model(LINE_MODEL)
    for page in pages.itertuples():
        lines = split_lines(load_image(page.image))
        pairs = match_lines(read_lines(processor, model, lines), page.text)
        rows = []
        for i, text, cer in pairs:
            name = f"{page.id}_{i:02d}.jpg"
            lines[i].save(LINE_DATA_DIR / name, quality=92)
            rows.append({"page": page.id, "split": page.split, "file": name, "text": text, "cer": cer})
        # Pages with no match still get a row, so they are not labelled again
        done = pd.concat([done, pd.DataFrame(rows or [{"page": page.id, "split": page.split}])])
        done.to_csv(labels_file, index=False)
        print(f"{page.id}: {len(pairs)} of {len(lines)} lines labelled")


class LineDataset(Dataset):
    """Line image -> pixel values, reference text -> label token ids."""

    def __init__(self, rows, processor):
        self.rows, self.processor = rows.reset_index(drop=True), processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.loc[i]
        image = load_image(LINE_DATA_DIR / row.file)
        pixels = self.processor(images=image, return_tensors="pt").pixel_values[0]
        labels = self.processor.tokenizer(row.text, max_length=64, truncation=True,
                                          padding="max_length", return_tensors="pt").input_ids[0]
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixels, "labels": labels}


def train_line_model(epochs: int, limit: int | None):
    """Fine-tune the line model on the labelled lines; keep the best epoch."""
    rows = pd.read_csv(LINE_DATA_DIR / "labels.csv").dropna(subset=["file"])
    train, val = rows[rows.split == "train"], rows[rows.split == "val"]
    if limit:
        train, val = train.head(limit), val.head(max(8, limit // 4))
    if val.empty:
        raise SystemExit("No validation lines yet. Run: python ocr.py label")
    print(f"{len(train)} training lines, {len(val)} validation lines")
    processor, model = load_model(LINE_MODEL)
    args = Seq2SeqTrainingArguments(
        output_dir=str(RUNS_DIR / "tuned"),
        # 4 lines x 2 accumulated steps = batches of 8; checkpointing keeps it within 16 GB
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        per_device_eval_batch_size=4, gradient_checkpointing=True,
        learning_rate=3e-5, warmup_steps=20,
        num_train_epochs=epochs, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=10, report_to="none", seed=SEED,
    )
    trainer = Seq2SeqTrainer(model=model, args=args,
                             train_dataset=LineDataset(train, processor),
                             eval_dataset=LineDataset(val, processor))
    trainer.train()
    save_trained(trainer, processor, TUNED_MODEL_DIR)


# ---------------------------------------------------------------- methods used by evaluate and the app

class Transcriber:
    """Loads a method once and transcribes page images with it."""

    def __init__(self, method: str):
        self.method = method
        if method == "page":
            if not PAGE_MODEL_DIR.exists():
                raise RuntimeError("models/page is missing. Download the trained models "
                                   "(see README) or run: python ocr.py train")
            self.processor, self.model = load_model(str(PAGE_MODEL_DIR))
        elif method == "lines":
            self.processor, self.model = load_model(LINE_MODEL)
        elif method == "tuned":
            if not TUNED_MODEL_DIR.exists():
                raise RuntimeError("models/tuned is missing. Download the trained models "
                                   "(see README) or run: python ocr.py train tuned")
            self.processor, self.model = load_model(str(TUNED_MODEL_DIR))
        else:
            raise ValueError(f"Unknown method '{method}'")

    def __call__(self, image: Image.Image) -> str:
        image = image.convert("RGB")
        if self.method == "page":
            return generate(self.processor, self.model, [image], MAX_TOKENS)[0]
        text = read_lines(self.processor, self.model, split_lines(image))
        return "\n".join(t for t in text if is_text(t))


METHODS = {
    "page": "Original: whole page squeezed to 384x384, TrOCR fine-tuned on 37 pages.",
    "lines": "Improved: page split into text lines, pretrained TrOCR reads each line.",
    "tuned": "Improved + fine-tuned: the line method, with TrOCR fine-tuned on lines of the training pages.",
}


# ---------------------------------------------------------------- evaluation

def evaluate(method: str, images: str, limit: int | None):
    pages = load_pages(images).query("split == 'test'")
    if limit:
        pages = pages.head(limit)
    transcribe = Transcriber(method)
    rows = []
    for page in pages.itertuples():
        start = time.time()
        prediction = transcribe(load_image(page.image))
        rows.append({"id": page.id, "seconds": round(time.time() - start, 1),
                     **score(page.text, prediction), "prediction": prediction})
        print(f"{page.id}: CER {rows[-1]['cer']:.1%}  ({rows[-1]['seconds']}s)")
    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    name = method if images == "scan" else f"{method}-{images}"
    results.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    print(f"{name}: mean CER {results.cer.mean():.1%}, WER {results.wer.mean():.1%}")


def load_results() -> dict[str, pd.DataFrame]:
    """Saved test results per run (page, page-hd, lines, ...), scored with the current score()."""
    reference = load_pages().set_index("id").text
    runs = [f"{m}{suffix}" for m in METHODS for suffix in ("", "-hd")]
    results = {}
    for run in runs:
        file = RESULTS_DIR / f"{run}.csv"
        if file.exists():
            df = pd.read_csv(file)
            # Re-score the saved predictions, so changes to score() need no new model run
            scores = [score(reference[i], str(p)) for i, p in zip(df.id, df.prediction.fillna(""))]
            df["cer"], df["wer"] = [s["cer"] for s in scores], [s["wer"] for s in scores]
            results[run] = df
    return results


def cer_chart(results: dict[str, pd.DataFrame]):
    """Bar chart of the character error rate per test page, one bar per run."""
    ids = sorted({i for df in results.values() for i in df.id}, key=lambda i: int(i[2:]))
    fig, ax = plt.subplots(figsize=(8, 3))
    width = 0.8 / len(results)
    for n, (run, df) in enumerate(results.items()):
        cer = df.set_index("id").reindex(ids).cer.clip(upper=1)
        ax.bar(np.arange(len(ids)) + n * width, cer, width, label=run)
    ax.set_xticks(np.arange(len(ids)) + 0.4 - width / 2, ids)
    ax.set(ylabel="Character error rate", ylim=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    return fig


def describe_run(run: str) -> str:
    """Readable name of a run, e.g. 'tuned-hd' -> method description + copy."""
    method, _, images = run.partition("-")
    copy = "Internet Archive copy (2000 px)" if images == "hd" else "Smithsonian scan (400 px)"
    return f"{METHODS[method]} {copy}."


# ---------------------------------------------------------------- report

def figure_to_html(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def write_report():
    pages = load_pages()
    results = load_results()
    if not results:
        raise SystemExit("No results yet. Run: python ocr.py evaluate page|lines|tuned")
    test = pages[pages.split == "test"]
    tokens = TrOCRProcessor.from_pretrained(BASE_MODEL).tokenizer(pages.text.tolist()).input_ids
    truncated = sum(len(t) > MAX_TOKENS for t in tokens)
    widths = [Image.open(p).width for p in pages.image]

    # Score table
    table = "".join(
        f"<tr><td><b>{m}</b><br><small>{describe_run(m)}</small></td><td>{df.cer.mean():.1%}</td>"
        f"<td>{df.wer.mean():.1%}</td><td>{df.seconds.mean():.0f}s</td></tr>" for m, df in results.items())

    chart = figure_to_html(cer_chart(results))

    # Training curves of the trained methods
    curve = ""
    for name, folder in [("original method", PAGE_MODEL_DIR), ("fine-tuned lines", TUNED_MODEL_DIR)]:
        if not (folder / "history.csv").exists():
            continue
        h = pd.read_csv(folder / "history.csv")
        fig, ax = plt.subplots(figsize=(7, 3))
        # Both use 2 accumulated steps, and the Trainer logs the sum of both losses; halve it
        train_log, val_log = h.dropna(subset=["loss"]), h.dropna(subset=["eval_loss"])
        ax.plot(train_log.epoch, train_log.loss / 2, label="training loss")
        ax.plot(val_log.epoch, val_log.eval_loss, marker="o", label="validation loss")
        ax.set(xlabel="Epoch", ylabel="Loss")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        curve += f"<h3>Training curve ({name})</h3>" + figure_to_html(fig)

    # Side-by-side transcriptions per test page
    examples = ""
    for page in test.itertuples():
        cells = f"<div><h4>Reference</h4><pre>{html.escape(page.text[:800])}</pre></div>"
        for m, df in results.items():
            row = df[df.id == page.id]
            if not row.empty:
                cells += (f"<div><h4>{m} · CER {row.cer.iloc[0]:.0%}</h4>"
                          f"<pre>{html.escape(str(row.prediction.iloc[0])[:800])}</pre></div>")
        examples += f"<h3>{page.id}</h3><div class='grid'>{cells}</div>"

    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(REPORT_TEMPLATE.format(
        n_pages=len(pages), n_train=(pages.split == "train").sum(), n_test=len(test),
        min_w=min(widths), max_w=max(widths), truncated=truncated, table=table,
        chart=chart, curve=curve, examples=examples), encoding="utf-8")
    print(f"Report written to {REPORT_FILE.relative_to(ROOT)}")


REPORT_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Banneker Almanac OCR</title>
<style>
  :root {{ --bg:#fff; --fg:#1d1d1d; --muted:#666; --line:#e3e3e3; --card:#f5f5f2; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#161616; --fg:#ececec; --muted:#9a9a9a; --line:#333; --card:#202020; }} }}
  body {{ background:var(--bg); color:var(--fg); font:15px/1.6 system-ui,sans-serif; max-width:1000px; margin:0 auto; padding:24px 16px; }}
  small, .muted {{ color:var(--muted) }}
  table {{ border-collapse:collapse; width:100% }} td, th {{ border-bottom:1px solid var(--line); padding:8px; text-align:left; vertical-align:top }}
  img {{ max-width:100%; background:#fff; border-radius:6px }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px }}
  .grid div {{ background:var(--card); border-radius:8px; padding:2px 12px }}
  pre {{ white-space:pre-wrap; font-size:12.5px; max-height:300px; overflow:auto }}
</style></head><body>
<h1>Reading Banneker's 1793 Almanac with OCR</h1>
<p class="muted">Findings page · code and how to run it: <a href="https://github.com/arzen07/banneker-almanac-ocr">github.com/arzen07/banneker-almanac-ocr</a></p>

<h2>What we did</h2>
<p>We turned old scanned pages of Benjamin Banneker's 1793 almanac into text using Microsoft's TrOCR model,
and checked the result against the Smithsonian volunteers' typed transcriptions.</p>

<h2>Data</h2>
<p>{n_pages} page scans from the Smithsonian, only {min_w}–{max_w} px wide, so the text is a few pixels tall.
We kept the original split: {n_train} pages to train, {n_test} pages to test, the rest to check training.
{truncated} of {n_pages} pages have more text than TrOCR can write in one go (510 tokens).</p>
<p>We also found a sharper copy of the same 1793 book on the Internet Archive (2000 px wide, runs marked <b>-hd</b>).
It has 42 of the pages, including all test pages. Same print, so the same transcriptions work.</p>

<h2>The three methods</h2>
<ul>
<li><b>page</b> (the original notebook): shrink the whole page to 384×384 and train TrOCR to write the whole page.
The lines end up about 3 pixels tall, so the model can't really see them.</li>
<li><b>lines</b>: cut the page into single text lines and let the ready-made TrOCR read one line at a time.
That is what TrOCR was built for. No training needed.</li>
<li><b>tuned</b>: same as lines, but TrOCR is trained a bit more on about 400 lines from this almanac.
Test pages are never used for training.</li>
</ul>

<h2>Results on the test pages</h2>
<p class="muted">CER = character error rate, WER = word error rate. Lower is better, 0% is perfect.
Table lines, spaces and the volunteers' notes like [Sun symbol] are ignored.</p>
<table><tr><th>Method</th><th>CER</th><th>WER</th><th>Time per page</th></tr>{table}</table>
{chart}
{curve}

<h2>Side by side</h2>
<p class="muted">First 800 characters of each.</p>
{examples}

<h2>What we learned</h2>
<ul>
<li>Cutting the page into lines helped the most. The model has to be able to see the letters.</li>
<li>A sharper copy of the book helped a lot (lines: 60% → 33% CER).</li>
<li>A little training on this almanac's lines took it to about 22% CER.</li>
<li>Text pages come out well (7–17% CER). Calendar and table pages are still hard (about 38%).</li>
</ul>

<h2>Next steps</h2>
<ul>
<li>Label more lines by hand, mostly from calendar and table pages.</li>
<li>Get the Smithsonian's full-size scans.</li>
<li>Try a model made for whole historical pages.</li>
<li>Test on more than 5 pages.</li>
</ul>
</body></html>"""


def download_models():
    """Fetch the trained models (page.zip, tuned.zip) from the GitHub release into models/."""
    import urllib.request
    import zipfile
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for name in ["page", "tuned"]:
        archive = models / f"{name}.zip"
        print(f"Downloading {name} model (about 700 MB)...")
        urllib.request.urlretrieve(f"{MODELS_URL}/{name}.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(models)
        archive.unlink()
    print("Models saved to models/")


# ---------------------------------------------------------------- command line

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["download", "train", "label", "evaluate", "report"])
    parser.add_argument("method", nargs="?", choices=list(METHODS))
    parser.add_argument("--epochs", type=int, help="default: 30 for page, 5 for tuned")
    parser.add_argument("--images", choices=list(IMAGE_SETS),
                        help="which copy of the book to read (default: scan; hd for label)")
    parser.add_argument("--limit", type=int, help="use only the first N pages (quick test)")
    args = parser.parse_args()

    if args.command == "download":
        download_models()
    elif args.command == "train":
        if args.method == "tuned":
            train_line_model(args.epochs or 5, args.limit)
        else:
            train_page_model(args.epochs or 30, args.limit)
    elif args.command == "label":
        build_line_data(args.images or "hd", args.limit)   # labels need the sharp copy
    elif args.command == "evaluate":
        if not args.method:
            parser.error("evaluate needs a method: " + ", ".join(METHODS))
        evaluate(args.method, args.images or "scan", args.limit)
    else:
        write_report()
