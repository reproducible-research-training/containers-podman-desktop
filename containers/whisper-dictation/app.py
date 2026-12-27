import os

import gradio as gr
from faster_whisper import WhisperModel

MODEL_SIZE = os.environ.get("WHISPER_MODEL", "tiny")

print(f"Loading Whisper model: {MODEL_SIZE}", flush=True)
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe(audio_path):
    if audio_path is None:
        return "Record or upload some audio first."
    segments, _ = model.transcribe(audio_path)
    return " ".join(segment.text.strip() for segment in segments)


demo = gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath"),
    outputs=gr.Textbox(label="Transcript"),
    title="Whisper dictation",
)
print("Open http://localhost:7860 in your browser", flush=True)
demo.launch(server_name="0.0.0.0", server_port=7860)
