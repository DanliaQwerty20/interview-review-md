import json
from threading import Event

import httpx
import openai

from interview_review.extraction import (
    _chunk_segments,
    extract_questions_locally,
    extract_questions_with_openrouter,
)
from interview_review.models import Segment


def test_local_extraction_finds_questions_and_skips_plain_answers() -> None:
    segments = [
        Segment(start=1, end=2, text="Расскажи про свой опыт с Kafka?"),
        Segment(start=3, end=5, text="Я использовал Spring Kafka."),
        Segment(start=6, end=8, text="Как обеспечить согласованность двух баз?"),
    ]

    result = extract_questions_locally(segments)

    assert [question.question for question in result.questions] == [
        "Расскажи про свой опыт с Kafka?",
        "Как обеспечить согласованность двух баз?",
    ]
    assert result.questions[0].topic == "Kafka и интеграции"


def test_local_extraction_can_skip_organizational_questions() -> None:
    segments = [Segment(start=1, end=2, text="Меня слышно?")]

    assert extract_questions_locally(segments).questions == []
    assert len(extract_questions_locally(segments, include_organizational=True).questions) == 1



def test_openrouter_analyzes_before_transcription_finishes_and_sorts_results(monkeypatch) -> None:
    actual_client = openai.OpenAI
    first_request_started = Event()
    second_result_collected = Event()
    request_starts: list[float] = []
    progress: list[tuple[int, int | None]] = []

    def request_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-6.2-sol"
        assert body["provider"]["require_parameters"] is True
        assert body["reasoning"]["effort"] == "low"
        assert body["response_format"]["json_schema"]["strict"] is True
        prompt = body["messages"][1]["content"]
        start = float(prompt.partition("): [")[2].partition(",")[0])
        request_starts.append(start)
        if start == 0:
            assert "[720.0–722.0]" in prompt
            first_request_started.set()
            assert second_result_collected.wait(timeout=5)
        if start == 720:
            assert "[710.0–712.0]" in prompt
            timestamps = [710, 720]
        else:
            timestamps = [710] if start == 0 else [start]
        questions = [
            {
                "start_seconds": timestamp,
                "end_seconds": timestamp + 2,
                "question": f"Вопрос из блока {start} с отметки {timestamp}?",
                "topic": "Тест",
                "kind": "substantive",
            }
            for timestamp in timestamps
        ]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"questions": questions}),
                        },
                    },
                ],
            },
        )

    def mock_client(**kwargs):
        transport = httpx.MockTransport(request_handler)
        return actual_client(http_client=httpx.Client(transport=transport), **kwargs)

    def transcript():
        for timestamp in range(0, 7200, 10):
            if timestamp == 750:
                assert first_request_started.wait(timeout=5)
            yield Segment(start=timestamp, end=timestamp + 2, text="Тестовая реплика")

    def report_progress(completed: int, total: int | None) -> None:
        progress.append((completed, total))
        if completed:
            second_result_collected.set()

    monkeypatch.setattr(openai, "OpenAI", mock_client)
    result = extract_questions_with_openrouter(
        transcript(),
        api_key="test-key",
        model="openai/gpt-6.2-sol",
        max_workers=2,
        progress_callback=report_progress,
    )

    assert sorted(request_starts) == list(range(0, 7200, 720))
    assert [question.start_seconds for question in result.questions] == [
        710, *range(720, 7200, 720)
    ]
    assert progress[-1] == (10, 10)


def test_chunks_keep_end_context_and_do_not_skip_after_silence() -> None:
    transcript = [
        Segment(start=timestamp, end=timestamp + 2, text="Тестовая реплика")
        for timestamp in (0, 710, 720, 3500, 4219, 4220)
    ]

    assert [
        (start, [segment.start for segment in context])
        for start, _, context in _chunk_segments(iter(transcript))
    ] == [
        (0, [0, 710, 720]),
        (720, [710, 720]),
        (3500, [3500, 4219, 4220]),
        (4220, [4219, 4220]),
    ]
