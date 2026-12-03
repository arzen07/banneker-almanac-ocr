"""Web app: see the results, and try any OCR method on a page or your own image.

Methods, pages and results all come from ocr.py, so this file does not change when
the model, data or technique changes.

Usage:
    python app.py        # then open http://127.0.0.1:7860
"""

import time

import gradio as gr
import pandas as pd

import ocr

# Every page of every copy of the book, e.g. "pg5 (test)"
PAGES = {name: {f"{p.id} ({p.split})": p for p in ocr.load_pages(name).itertuples()}
         for name in ocr.IMAGE_SETS}
DEFAULT_METHOD = "tuned" if ocr.TUNED_MODEL_DIR.exists() else "lines"
_loaded = {}  # one model in memory at a time


# ---------------------------------------------------------------- results tab

def results_summary(results) -> pd.DataFrame:
    """One row per run: its mean scores and what it is."""
    return pd.DataFrame([{"Run": run, "CER": f"{df.cer.mean():.1%}", "WER": f"{df.wer.mean():.1%}",
                          "Seconds per page": round(df.seconds.mean()),
                          "Description": ocr.describe_run(run)}
                         for run, df in results.items()])


def compare_page(page_id: str) -> str:
    """Reference and every run's transcription for one test page."""
    reference = ocr.load_pages().set_index("id").text[page_id]
    parts = [f"### Reference\n```\n{reference[:1500]}\n```"]
    for run, df in ocr.load_results().items():
        row = df[df.id == page_id]
        if not row.empty:
            parts.append(f"### {run} · CER {row.cer.iloc[0]:.0%}\n"
                         f"```\n{str(row.prediction.iloc[0])[:1500]}\n```")
    return "\n".join(parts)


# ---------------------------------------------------------------- try-it tab

def get_transcriber(method: str) -> ocr.Transcriber:
    if method not in _loaded:
        _loaded.clear()
        _loaded[method] = ocr.Transcriber(method)
    return _loaded[method]


def show_sample(images: str, label: str | None):
    """Load a page and its reference transcription."""
    page = PAGES[images].get(label)
    if page is None:
        return None, ""
    return ocr.load_image(page.image), page.text


def transcribe(method: str, image, reference: str):
    if image is None:
        return "", "Pick a page or upload an image first."
    try:
        start = time.time()
        prediction = get_transcriber(method)(image)
    except RuntimeError as error:          # e.g. a trained model is missing
        raise gr.Error(str(error))
    summary = f"**{method}** took {time.time() - start:.0f}s."
    if reference.strip():
        s = ocr.score(reference, prediction)
        summary += f" Character error rate **{s['cer']:.0%}**, word error rate **{s['wer']:.0%}**."
    return prediction, summary


# ---------------------------------------------------------------- layout

with gr.Blocks(title="Almanac OCR") as app:
    gr.Markdown("# Almanac OCR\nReading Benjamin Banneker's 1793 almanac with TrOCR.")

    with gr.Tab("Results"):
        results = ocr.load_results()
        gr.Markdown("Scores on the 5 test pages, which no model saw during training. "
                    "CER and WER are character and word error rates: lower is better, 0% is perfect.")
        gr.Dataframe(results_summary(results), interactive=False, wrap=True)
        gr.Plot(ocr.cer_chart(results), label="Character error rate per test page")
        test_ids = sorted({i for df in results.values() for i in df.id}, key=lambda i: int(i[2:]))
        page_pick = gr.Dropdown(test_ids, value=test_ids[0], label="Compare transcriptions for page")
        comparison = gr.Markdown(compare_page(test_ids[0]))
        page_pick.change(compare_page, page_pick, comparison)

    with gr.Tab("Try it"):
        with gr.Row():
            with gr.Column():
                method = gr.Radio(list(ocr.METHODS), value=DEFAULT_METHOD, label="Method")
                method_info = gr.Markdown(ocr.METHODS[DEFAULT_METHOD])
                images = gr.Radio(list(ocr.IMAGE_SETS), value="hd", label="Copy of the book",
                                  info="scan: Smithsonian, 400 px wide · hd: Internet Archive, 2000 px wide")
                sample = gr.Dropdown(list(PAGES["hd"]), label="Page")
                image = gr.Image(type="pil", label="Page image (or upload your own)", height=560)
                run = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                summary = gr.Markdown()
                prediction = gr.Textbox(label="Model transcription", lines=18)
                reference = gr.Textbox(label="Reference transcription (optional, used for scoring)",
                                       lines=12)

        method.change(lambda m: ocr.METHODS[m], method, method_info)
        images.change(lambda i: gr.Dropdown(choices=list(PAGES[i]), value=None), images, sample)
        sample.change(show_sample, [images, sample], [image, reference])
        run.click(transcribe, [method, image, reference], [prediction, summary])

if __name__ == "__main__":
    app.launch()
