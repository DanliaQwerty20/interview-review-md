from collections.abc import Callable, Iterator
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO

from .models import Segment

ProgressCallback = Callable[[float, str], None]


def create_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_media(
    model: Any,
    media_path: str | Path | BinaryIO,
    language: str | None = None,
    progress_callback: ProgressCallback | None = None,
    *,
    batch_size: int = 1,
) -> tuple[list[Segment], str, float]:
    segments, detected_language, duration = transcribe_segments(
        model, media_path, language, progress_callback, batch_size=batch_size
    )
    return list(segments), detected_language, duration


def transcribe_segments(
    model: Any,
    media: str | Path | BinaryIO,
    language: str | None = None,
    progress_callback: ProgressCallback | None = None,
    *,
    batch_size: int = 1,
) -> tuple[Iterator[Segment], str, float]:
    transcribe = model.transcribe
    batch_options = {}
    if batch_size > 1:
        from faster_whisper import BatchedInferencePipeline

        transcribe = BatchedInferencePipeline(model).transcribe
        batch_options["batch_size"] = batch_size
        # Shorter windows reduce skipped speech when an unfinished timestamped segment is dropped.
        batch_options["chunk_length"] = 15

    raw_segments, info = transcribe(
        str(media) if isinstance(media, Path) else media,
        language=language or None,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
        without_timestamps=False,
        word_timestamps=False,
        **batch_options,
    )

    def consume_segments() -> Iterator[Segment]:
        duration = max(float(info.duration), 1.0)
        last_update = 0.0
        for item in raw_segments:
            text = item.text.strip()
            if not text:
                continue
            segment = Segment(start=item.start, end=item.end, text=text)
            if progress_callback:
                now = monotonic()
                if now - last_update >= 0.25:
                    progress_callback(min(segment.end / duration, 1.0), text)
                    last_update = now
            yield segment
        if progress_callback:
            progress_callback(1.0, "Расшифровка завершена")

    return consume_segments(), info.language, float(info.duration)
