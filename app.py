import json
import os
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import streamlit as st

from interview_review.extraction import (
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_OPENROUTER_WORKERS,
    extract_questions_locally,
    extract_questions_with_openrouter,
)
from interview_review.models import Segment
from interview_review.report import render_questions_markdown, render_transcript_markdown
from interview_review.transcription import (
    create_whisper_model,
    transcribe_media,
    transcribe_segments,
)

st.set_page_config(page_title="Interview → Markdown", page_icon="🎙️", layout="wide")


@st.cache_resource(show_spinner=False)
def load_whisper_model(model_size: str, device: str, compute_type: str):
    return create_whisper_model(model_size, device, compute_type)


def main() -> None:
    st.title("🎙️ Interview → Markdown")
    st.caption("Загрузите запись собеседования и получите список вопросов с таймкодами.")

    with st.sidebar:
        st.header("Настройки")
        whisper_model = st.selectbox(
            "Модель распознавания",
            ["small", "medium", "large-v3"],
            index=0,
            help="Чем крупнее модель, тем выше точность и требования к памяти.",
        )
        device = st.selectbox("Устройство", ["cpu", "cuda"], index=0)
        compute_type = st.selectbox(
            "Тип вычислений",
            ["int8", "float16", "float32"],
            index=0 if device == "cpu" else 1,
        )
        batch_size = st.slider(
            "Размер пакета Whisper",
            min_value=1,
            max_value=16,
            value=4 if device == "cpu" else 8,
            help="Большие пакеты требуют больше памяти. Размер 1 включает последовательный режим.",
        )
        language = st.text_input("Язык (пусто = определить автоматически)", value="ru")
        analysis_mode = st.radio(
            "Анализ вопросов",
            ["Точный — OpenRouter", "Локальный — без API"],
            help="Точный режим лучше отличает интервьюеров от кандидата.",
        )
        use_openrouter = analysis_mode.startswith("Точный")
        api_key = ""
        openrouter_model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
        max_workers = DEFAULT_OPENROUTER_WORKERS
        if use_openrouter:
            api_key = st.text_input(
                "Ключ API OpenRouter",
                value=os.getenv("OPENROUTER_API_KEY", ""),
                type="password",
            ).strip()
            openrouter_model = st.text_input("Модель OpenRouter", value=openrouter_model).strip()
            max_workers = st.slider(
                "Одновременные запросы к OpenRouter",
                min_value=1,
                max_value=8,
                value=max_workers,
            )
            st.caption("В OpenRouter отправляется текст расшифровки с таймкодами.")
        include_organizational = st.checkbox("Включать служебные вопросы", value=False)

    uploaded = st.file_uploader(
        "MP4, MP3, WAV, M4A или WebM",
        type=["mp4", "mp3", "wav", "m4a", "webm", "mov"],
    )

    if uploaded is not None:
        left, right = st.columns([2, 1])
        with left:
            st.info(f"Файл: **{uploaded.name}**, размер: **{uploaded.size / 1024 / 1024:.1f} МБ**")
        with right:
            start = st.button("Начать обработку", type="primary", use_container_width=True)
    else:
        start = False

    if start:
        if use_openrouter and (not api_key or not openrouter_model):
            st.error("Для точного режима укажите ключ API и модель OpenRouter.")
            return
        process_upload(
            uploaded=uploaded,
            whisper_model=whisper_model,
            device=device,
            compute_type=compute_type,
            language=language.strip() or None,
            use_openrouter=use_openrouter,
            api_key=api_key,
            openrouter_model=openrouter_model,
            max_workers=max_workers,
            batch_size=batch_size,
            include_organizational=include_organizational,
        )

    show_results()


def process_upload(**settings) -> None:
    started = perf_counter()
    uploaded = settings["uploaded"]
    transcription_bar = st.progress(0, text="Подготовка модели распознавания…")
    analysis_status = st.empty()

    def transcription_progress(value: float, text: str) -> None:
        transcription_bar.progress(value, text=f"Расшифровка: {value:.0%} — {text[:70]}")

    def analysis_progress(completed: int, total: int | None) -> None:
        if total is None:
            analysis_status.caption(f"OpenRouter · обработано блоков: {completed}")
        elif total:
            analysis_status.progress(completed / total, text=f"OpenRouter · {completed} из {total}")
        else:
            analysis_status.caption("OpenRouter · в расшифровке нет реплик")

    try:
        model = load_whisper_model(
            settings["whisper_model"], settings["device"], settings["compute_type"]
        )
        uploaded.seek(0)
        transcription_options = {
            "language": settings["language"],
            "progress_callback": transcription_progress,
            "batch_size": settings["batch_size"],
        }
        if settings["use_openrouter"]:
            transcript, detected_language, duration = transcribe_segments(
                model, uploaded, **transcription_options
            )
            segments: list[Segment] = []

            def collect_transcript() -> Iterator[Segment]:
                for segment in transcript:
                    segments.append(segment)
                    yield segment

            result = extract_questions_with_openrouter(
                collect_transcript(),
                api_key=settings["api_key"],
                model=settings["openrouter_model"],
                include_organizational=settings["include_organizational"],
                progress_callback=analysis_progress,
                max_workers=settings["max_workers"],
            )
        else:
            segments, detected_language, duration = transcribe_media(
                model, uploaded, **transcription_options
            )
            result = extract_questions_locally(
                segments, include_organizational=settings["include_organizational"]
            )

        report = render_questions_markdown(uploaded.name, duration, detected_language, result)
        transcript_markdown = render_transcript_markdown(uploaded.name, segments)
        jsonl = "\n".join(
            json.dumps(segment.model_dump(), ensure_ascii=False) for segment in segments
        )
        st.session_state["interview_results"] = {
            "report": report,
            "transcript": transcript_markdown,
            "jsonl": jsonl,
            "source_stem": Path(uploaded.name).stem,
            "question_count": len(result.questions),
        }
        elapsed = round(perf_counter() - started)
        st.success(f"Найдено вопросов: {len(result.questions)} · Время обработки: {elapsed} с")
    except Exception as error:
        st.exception(error)


def show_results() -> None:
    result = st.session_state.get("interview_results")
    if not result:
        return
    st.divider()
    st.subheader(f"Результат · {result['question_count']} вопросов")
    st.markdown(result["report"])
    first, second, third = st.columns(3)
    first.download_button(
        "Скачать вопросы (.md)",
        data=result["report"],
        file_name=f"{result['source_stem']}_questions.md",
        mime="text/markdown",
        use_container_width=True,
    )
    second.download_button(
        "Скачать расшифровку (.md)",
        data=result["transcript"],
        file_name=f"{result['source_stem']}_transcript.md",
        mime="text/markdown",
        use_container_width=True,
    )
    third.download_button(
        "Скачать JSONL",
        data=result["jsonl"],
        file_name=f"{result['source_stem']}_transcript.jsonl",
        mime="application/x-ndjson",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()

