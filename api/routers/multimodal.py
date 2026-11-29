"""
多模态上传接口：Web控制台上传图片/音频/视频，复用 ingestion/multimodal/ 已有的
"识别类型 → 提取文字（OCR/ASR/关键帧OCR）→ 转raw_text" 链路，不重新实现任何提取逻辑。

两个端点：
- POST /api/v1/multimodal/extract  只提取文字不入库，供智能问答附件使用
- POST /api/v1/multimodal/ingest   提取文字后走完整入库链路，供舆情提交面板使用
"""
import asyncio
import uuid
from pathlib import Path

from config.paths import PROJECT_ROOT

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from api.deps import get_tenant_id, require_api_key, rate_limit
from ingestion.multimodal import image_processor, video_processor
from ingestion.multimodal.normalizer import detect_media_type

router = APIRouter(prefix="/api/v1/multimodal", tags=["多模态"],
                   dependencies=[Depends(require_api_key)])

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
ALLOWED_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS
MAX_FILE_SIZE = 200 * 1024 * 1024  # 200MB，视频文件可能很大


def _media_type(path: Path) -> str:
    """在 normalizer 的 image/video 识别基础上补充纯音频类型
    （normalizer只认image/video，音频文件会被它当text，这里显式区分出来走ASR）"""
    mt = detect_media_type(str(path))
    if mt == "text" and path.suffix.lower() in AUDIO_EXTS:
        return "audio"
    return mt


def _extract_raw_text(path: Path, caption: str) -> tuple[str, str]:
    """同步提取：返回 (raw_text, media_type)。音频直接走whisper转写，
    图片/视频复用各自的build_raw_text（内部已合并OCR/ASR/说明文字）。"""
    mt = _media_type(path)
    if mt == "image":
        return image_processor.build_raw_text(str(path), caption=caption), mt
    if mt == "video":
        return video_processor.build_raw_text(str(path), caption=caption), mt
    if mt == "audio":
        # 纯音频：直接转写（_transcribe_audio内部按ASR_PROVIDER分发local/cloud）
        try:
            text = video_processor._transcribe_audio(str(path))
        except Exception as e:
            text = ""
            if caption.strip():
                text = caption.strip()
            else:
                raise HTTPException(status_code=502,
                                    detail=f"音频转写失败（请检查faster-whisper是否安装、ASR_PROVIDER配置）：{e}")
        parts = [p for p in [caption.strip(), text.strip()] if p]
        return "\n".join(parts), mt
    return caption, mt


def _empty_reason(media_type: str) -> str:
    hints = {
        "image": "图片未提取到文字：请确认本机已安装 tesseract-OCR（含中文包 chi_sim）和 pytesseract/Pillow。",
        "video": "视频未提取到内容：请确认 ffmpeg 可用、faster-whisper 已安装（ASR转写+关键帧OCR都失败时为空）。",
        "audio": "音频未提取到内容：请确认 faster-whisper 已安装、音频语言与 ASR_LANGUAGE 配置匹配。",
    }
    return hints.get(media_type, "未提取到任何文字内容。")


def _save_upload(file: UploadFile) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 {ext or '(无后缀)'}。支持：图片 "
                   f"{'/'.join(sorted(IMAGE_EXTS))}、视频 {'/'.join(sorted(VIDEO_EXTS))}、"
                   f"音频 {'/'.join(sorted(AUDIO_EXTS))}",
        )
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'upload').name}"
    path = UPLOAD_DIR / safe_name
    size = 0
    with path.open("wb") as f:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="文件超过200MB上限")
            f.write(chunk)
    if size == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传文件为空")
    return path


@router.post("/extract", summary="上传图片/音频/视频，只提取文字不入库（智能问答附件用）")
async def multimodal_extract(
    file: UploadFile = File(...),
    caption: str = Form(""),
    tenant_id: str = Depends(get_tenant_id),
):
    path = _save_upload(file)
    try:
        raw_text, media_type = await asyncio.to_thread(_extract_raw_text, path, caption or "")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"内容提取失败：{e}")

    result = {
        "filename": file.filename,
        "media_type": media_type,
        "chars": len(raw_text),
        "raw_text": raw_text,
        "saved_path": str(path),
    }
    if not raw_text.strip():
        result["empty"] = True
        result["reason"] = _empty_reason(media_type)
    else:
        result["empty"] = False
    return result


@router.post("/ingest", summary="上传图片/音频/视频并走完整入库链路（清洗→分析→预警→入库）")
async def multimodal_ingest(
    file: UploadFile = File(...),
    caption: str = Form(""),
    source: str = Form("Web控制台上传"),
    date: str = Form(None),
    source_type: str = Form(None),
    tenant_id: str = Depends(get_tenant_id),
):
    rate_limit(tenant_id)
    path = _save_upload(file)

    from ingestion.multimodal.normalizer import process_input
    try:
        result = await asyncio.to_thread(
            process_input,
            text=caption or "",
            file_path=str(path),
            source=source or "Web控制台上传",
            date=date or None,
            tenant_id=tenant_id,
            source_type=source_type or None,
        )
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"多模态入库失败（请检查LLM API Key/OCR/ASR等依赖是否配置好）：{e}",
        )

    if result.get("skipped"):
        raise HTTPException(status_code=422, detail=result.get("reason", "未提取到任何文字内容"))
    return result
