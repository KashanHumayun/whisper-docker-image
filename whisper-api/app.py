import os, tempfile, os.path as op
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware   # 👈 add this
from faster_whisper import WhisperModel

MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
model = WhisperModel(MODEL_SIZE, compute_type=COMPUTE_TYPE)

app = FastAPI(title="Whisper Transcriber")

# ✅ CORS: allow all origins for now (good for testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # in production, replace with your exact domains
    allow_credentials=False,    # must be False when allow_origins=["*"]
    allow_methods=["*"],        # includes POST and preflight OPTIONS
    allow_headers=["*"],
    max_age=86400,
)

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE, "compute_type": COMPUTE_TYPE}

@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    task: str = Form("transcribe"),
    language: str | None = Form(None),
    prompt: str | None = Form(None)
):
    if not file.filename:
        raise HTTPException(400, "Missing file")
    with tempfile.NamedTemporaryFile(delete=False, suffix=op.splitext(file.filename)[1]) as tmp:
        tmp.write(await file.read()); tmp_path = tmp.name
    segments, info = model.transcribe(
        tmp_path, task=task, language=language, beam_size=1, initial_prompt=prompt
    )
    text = "".join(s.text for s in segments).strip()
    os.remove(tmp_path)
    return JSONResponse({"text": text, "language": info.language, "duration": info.duration, "model": MODEL_SIZE})
