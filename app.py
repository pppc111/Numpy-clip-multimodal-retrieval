"""FastAPI service for the local NumPy CLIP demo."""

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, UnidentifiedImageError

from clip import CLIP
from retrieval import DEMO_ROOT, ROOT, Gallery


MAX_UPLOAD = 8 * 1024 * 1024
CHART_LOCK = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.gallery = Gallery(CLIP())
    yield


app = FastAPI(title="NumPy CLIP 图文检索", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/gallery-images", StaticFiles(directory=DEMO_ROOT / "images"), name="gallery_images")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/gallery")
def gallery_info(request: Request):
    return {"count": len(request.app.state.gallery.records)}


def validate_k(top_k, count):
    if not 1 <= top_k <= count:
        raise HTTPException(422, f"结果数量应在 1 到 {count} 之间。")


def plot_scores(scores, best):
    # Matplotlib renders into memory. Serialize rendering across web requests.
    with CHART_LOCK:
        figure = Figure(figsize=(8, 2.6), dpi=135, layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        rows = [f"{index:02d}" for index in range(1, len(scores) + 1)]
        colors = ["#c75d39" if i == best else "#426e70" for i in range(len(scores))]
        axes.bar(rows, scores, color=colors, width=0.64, zorder=3)
        axes.set(xlabel="Gallery row", ylabel="Cosine similarity", ylim=(-1, 1))
        axes.axhline(0, color="#738181", linewidth=0.8)
        axes.grid(axis="y", color="#e2e9e7", linewidth=0.8, zorder=0)
        axes.spines[["top", "right"]].set_visible(False)
        output = BytesIO()
        figure.savefig(output, format="png")
        return base64.b64encode(output.getvalue()).decode("ascii")


def search_response(request, results):
    matches, scores, best = results
    for match in matches:
        filename = Path(match.pop("image")).name
        match["image_url"] = request.url_for("gallery_images", path=filename).path
    return {
        "matches": matches,
        "scores": [
            {"row_number": row_number, "score": score}
            for row_number, score in enumerate(scores, 1)
        ],
        "best_row_number": best + 1,
        "chart_png": plot_scores(scores, best),
    }


@app.post("/search/text")
def search_text(request: Request, query: str = Form(), top_k: int = Form(3)):
    gallery = request.app.state.gallery
    validate_k(top_k, len(gallery.records))
    query = query.strip()
    if not 1 <= len(query) <= 500:
        raise HTTPException(422, "请输入 1 到 500 个字符的查询文字。")
    return search_response(request, gallery.search_text(query, top_k))


@app.post("/search/image")
def search_image(request: Request, image: UploadFile = File(), top_k: int = Form(3)):
    gallery = request.app.state.gallery
    validate_k(top_k, len(gallery.records))
    content = image.file.read(MAX_UPLOAD + 1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "图片大小请控制在 8 MB 以内。")

    with TemporaryDirectory(prefix="clip-query-") as temp:
        query_path = Path(temp) / "query"
        query_path.write_bytes(content)
        try:
            results = gallery.search_image(query_path, top_k)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(422, "无法读取图片，请选择有效的 JPEG、PNG 或 WebP 文件。") from error
    return search_response(request, results)
