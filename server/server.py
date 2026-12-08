"""Server untuk app Flutter AI Image Dehazer.

Taruh file ini di folder yang sama dengan app.py (sejajar style_dehaze-main).

Install : pip install fastapi uvicorn python-multipart
Jalankan: uvicorn server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "style_dehaze-main"
sys.path.insert(0, str(MODEL_DIR))

from inference_adapter import DehazingAPIError, MODEL_NAME, run_dehazing  # noqa: E402
from metrics import calculate_psnr_ssim  # noqa: E402

DRIVE_FOLDER_URL = ()
DRIVE_DIR = BASE_DIR / "drive_images"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_MB = 10

app = FastAPI(title="AI Image Dehazer API")
_drive_cache: Optional[list] = None


def drive_images(refresh: bool = False) -> list:
    global _drive_cache
    if _drive_cache is None or refresh:
        import gdown

        DRIVE_DIR.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(
            url=DRIVE_FOLDER_URL,
            output=str(DRIVE_DIR),
            quiet=True,
            use_cookies=False,
        )
        _drive_cache = sorted(
            p
            for p in DRIVE_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    return _drive_cache


def load_image(upload: UploadFile, min_side: int = 1) -> Image.Image:
    data = upload.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"Ukuran file melewati batas {MAX_UPLOAD_MB} MB.")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "File tidak dapat dibaca sebagai gambar yang valid.")
    if img.width < min_side or img.height < min_side:
        raise HTTPException(
            400, f"Gambar terlalu kecil. Gunakan minimal {min_side} x {min_side} piksel."
        )
    return img


@app.get("/info")
def info():
    return {"model": MODEL_NAME}


@app.get("/drive")
def drive_list():
    return [
        str(p.relative_to(DRIVE_DIR)).replace("\\", "/") for p in drive_images()
    ]


@app.get("/drive/file")
def drive_file(name: str):
    target = (DRIVE_DIR / name).resolve()
    if DRIVE_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(400, "File tidak valid.")
    return FileResponse(target)


@app.post("/dehaze")
def dehaze(
    image: UploadFile = File(...),
    reference: Optional[UploadFile] = File(None),
):
    input_image = load_image(image, min_side=16)

    try:
        output_image, _model_info = run_dehazing(input_image)
    except DehazingAPIError as exc:
        print("DEHAZING ERROR:", repr(exc), flush=True)
        raise HTTPException(502, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    if not isinstance(output_image, Image.Image):
        raise HTTPException(500, "Model tidak mengembalikan gambar yang dapat dibaca.")
    output_image = output_image.convert("RGB")

    headers = {
        "X-Out-W": str(output_image.width),
        "X-Out-H": str(output_image.height),
    }

    if reference is not None:
        ref_image = load_image(reference)
        if ref_image.size != output_image.size:
            headers["X-Metrics-Warning"] = "dimension-mismatch"
        else:
            psnr, ssim = calculate_psnr_ssim(output_image, ref_image)
            headers["X-PSNR"] = f"{float(psnr):.4f}"
            headers["X-SSIM"] = f"{float(ssim):.4f}"

    buf = io.BytesIO()
    output_image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png", headers=headers)