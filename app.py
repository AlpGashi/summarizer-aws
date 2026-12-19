import gradio as gr
from transformers import pipeline

MODEL_NAME = "sshleifer/distilbart-cnn-6-6"
MAX_CHARS = 2500
MIN_CHARS = 30

# Load model once at startup on CPU
summarizer = pipeline("summarization", model=MODEL_NAME, device=-1)


def summarize_text(text: str, max_len: int, min_len: int):
    if not text or not text.strip():
        return "Please enter some text to summarize."

    cleaned = text.strip()

    if len(cleaned) < MIN_CHARS:
        return f"Input is too short. Please provide at least {MIN_CHARS} characters."

    if len(cleaned) > MAX_CHARS:
        return (
            f"Input exceeds the safety limit of {MAX_CHARS} characters "
            f"(you entered {len(cleaned)}). Please shorten your text."
        )

    if min_len >= max_len:
        return "Minimum summary length must be smaller than maximum summary length."

    try:
        result = summarizer(
            cleaned,
            max_length=int(max_len),
            min_length=int(min_len),
            do_sample=False,
            truncation=True,
        )
        return result[0]["summary_text"]
    except Exception as e:
        return f"Summarization failed: {str(e)}"


demo = gr.Interface(
    fn=summarize_text,
    inputs=[
        gr.Textbox(
            label=f"Input Text (max {MAX_CHARS} characters)",
            placeholder="Paste an article or paragraph to summarize...",
            lines=8,
        ),
        gr.Slider(30, 200, value=120, step=10, label="Max summary tokens"),
        gr.Slider(10, 80, value=30, step=5, label="Min summary tokens"),
    ],
    outputs=gr.Textbox(label="Summary", lines=5),
    title="Text Summarization Service (NSSA-102)",
    description=(
        f"CPU-hosted Hugging Face model (`{MODEL_NAME}`). "
        "Inputs are capped at 2,500 characters. No text or personal data is stored or logged."
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)