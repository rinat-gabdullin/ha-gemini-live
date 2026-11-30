"""Tests for the Gemini Live TTS platform."""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock
import wave

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.gemini_live.const import (
    CONF_SUPPORT_BARGE_IN,
    DOMAIN,
    GEMINI_TURN_STORE_KEY,
)
from custom_components.gemini_live.runtime import AudioStream, TurnStore
from custom_components.gemini_live.tts import GeminiLiveTTS
from custom_components.gemini_live.utils import pcm_to_wav, streaming_wav_header


@dataclass
class _InterruptResponse:
    """Represent the response type provided by Core with interrupt support."""

    extension: str
    data_gen: AsyncGenerator[bytes]


@dataclass
class _LegacyResponse:
    """Represent the response type provided by older Core versions."""

    extension: str
    data_gen: AsyncGenerator[bytes]


class _TurnStore:
    def __init__(self, audio: AudioStream) -> None:
        self.audio = audio

    def take_streaming_audio(self, _message: str) -> AudioStream:
        return self.audio


async def _message_gen() -> AsyncGenerator[str]:
    yield "-- gemini live --"


@pytest.fixture(autouse=True)
def _core_supports_interruption(monkeypatch: pytest.MonkeyPatch):
    """Pretend Core provides the complete TTS interruption path."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.supports_tts_interruption",
        lambda: True,
    )


def _make_tts(*, barge_in: bool, audio: AudioStream) -> GeminiLiveTTS:
    entry = SimpleNamespace(
        entry_id="test-entry",
        data={},
        options={CONF_SUPPORT_BARGE_IN: barge_in},
    )
    entity = GeminiLiveTTS(entry)
    entity.hass = SimpleNamespace(
        data={DOMAIN: {entry.entry_id: {GEMINI_TURN_STORE_KEY: _TurnStore(audio)}}}
    )
    return entity


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_core_interrupt_support_is_only_used_for_barge_in(
    monkeypatch: pytest.MonkeyPatch,
    barge_in: bool,
) -> None:
    """Use Core's optional interruption API only when barge-in is enabled."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse",
        _InterruptResponse,
    )
    audio = AudioStream()
    on_audio_interrupt = Mock()
    entity = _make_tts(barge_in=barge_in, audio=audio)
    request = SimpleNamespace(
        message_gen=_message_gen(),
        on_audio_interrupt=on_audio_interrupt,
        options={},
    )

    response = await entity.async_stream_tts_audio(request)
    assert entity.supports_audio_interrupt is barge_in

    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    audio.interrupt()
    assert on_audio_interrupt.call_count == int(barge_in)
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_barge_in_remains_compatible_with_legacy_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep streaming with barge-in disabled when Core has no interruption API."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _LegacyResponse
    )
    audio = AudioStream()
    entity = _make_tts(barge_in=False, audio=audio)
    request = SimpleNamespace(message_gen=_message_gen())

    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    audio.interrupt()
    audio.finish()
    await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_interruptible_tts_rejects_non_native_audio() -> None:
    """Do not label native 16 kHz audio as a satellite's different requested rate."""
    entity = _make_tts(barge_in=True, audio=AudioStream())
    request = SimpleNamespace(options={"preferred_sample_rate": 48000})
    with pytest.raises(HomeAssistantError, match="16 kHz"):
        await entity.async_stream_tts_audio(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
@pytest.mark.parametrize("cached_audio", [False, True])
async def test_buffered_and_silent_wav_support_interruptible_playback(
    monkeypatch: pytest.MonkeyPatch, barge_in: bool, cached_audio: bool
) -> None:
    """Preserve PCM while framing every barge-in fallback as a streaming WAV."""
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.TTSAudioResponse", _InterruptResponse
    )
    entity = _make_tts(barge_in=barge_in, audio=AudioStream())
    store = TurnStore()
    pcm = b"\x01\x02" * 100
    if cached_audio:
        store.add_audio("-- gemini live --", pcm_to_wav(pcm))
    else:
        pcm = b"\x00" * 32000
    entity.hass.data[DOMAIN][entity.entry.entry_id][GEMINI_TURN_STORE_KEY] = store
    request = SimpleNamespace(message_gen=_message_gen(), options={})

    response = await entity.async_stream_tts_audio(request)
    chunks = [chunk async for chunk in response.data_gen]
    if barge_in:
        assert chunks == [streaming_wav_header(), pcm]
    else:
        assert chunks == [pcm_to_wav(pcm)]
    with wave.open(io.BytesIO(b"".join(chunks)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.readframes(wav.getnframes()) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize("barge_in", [False, True])
async def test_placeholder_tts_waits_for_all_live_audio(barge_in: bool) -> None:
    """Issue #15: finishing placeholder text must not finish live playback."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    entity = _make_tts(barge_in=barge_in, audio=audio)
    text_finished = asyncio.Event()

    async def message() -> AsyncGenerator[str]:
        yield "-- gemini live -- unique-turn"
        text_finished.set()

    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=message(), options={})
    )
    assert await anext(response.data_gen) == streaming_wav_header(
        16000 if barge_in else 24000
    )
    await asyncio.wait_for(text_finished.wait(), 1)

    # Text is already exhausted, but more provider audio may still arrive.
    pending_chunk = asyncio.create_task(anext(response.data_gen))
    try:
        done, _ = await asyncio.wait([pending_chunk], timeout=0.05)
        assert not done
        await audio.add_chunk(b"first audio")
        assert await asyncio.wait_for(pending_chunk, 1) == b"first audio"
        await audio.add_chunk(b"last audio")
        audio.finish()
        assert await anext(response.data_gen) == b"last audio"
        with pytest.raises(StopAsyncIteration):
            await anext(response.data_gen)
        cancelled.assert_not_called()
    finally:
        pending_chunk.cancel()
        await asyncio.gather(pending_chunk, return_exceptions=True)
        await response.data_gen.aclose()


@pytest.mark.asyncio
async def test_closing_tts_cancels_live_audio_and_message_drain() -> None:
    """Closing playback must not wait for the remaining conversation text."""
    cancelled = Mock()
    audio = AudioStream(on_cancel=cancelled)
    await audio.add_chunk(b"audio")
    entity = _make_tts(barge_in=True, audio=audio)

    async def message() -> AsyncGenerator[str]:
        yield "-- gemini live --"
        await asyncio.Event().wait()

    request = SimpleNamespace(
        message_gen=message(), options={}, on_audio_interrupt=Mock()
    )
    response = await entity.async_stream_tts_audio(request)
    await anext(response.data_gen)
    assert await anext(response.data_gen) == b"audio"
    async with asyncio.timeout(1):
        await response.data_gen.aclose()
    cancelled.assert_called_once()
    audio.interrupt()
    request.on_audio_interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_native_rate_stream_is_resampled_when_consumer_asks_for_16k() -> None:
    """ESPHome satellites stream WAV over the API and require 16 kHz."""
    audio = AudioStream()
    entity = _make_tts(barge_in=False, audio=audio)
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(
            message_gen=_message_gen(),
            options={"preferred_format": "wav", "preferred_sample_rate": 16000},
        )
    )
    assert await anext(response.data_gen) == streaming_wav_header(16000)

    # 7 samples at 24 kHz: two complete 3-sample groups plus one carried over.
    pcm_24k = b"".join(int(v).to_bytes(2, "little", signed=True) for v in range(7))
    await audio.add_chunk(pcm_24k[:5])  # split mid-sample on purpose
    await audio.add_chunk(pcm_24k[5:])
    audio.finish()
    body = b"".join([chunk async for chunk in response.data_gen])

    from custom_components.gemini_live.utils import resample_24k_to_16k

    assert body == resample_24k_to_16k(pcm_24k[:12]) + resample_24k_to_16k(pcm_24k[12:])
    assert len(body) // 2 == 5  # 7 samples * 2/3, rounded as the resampler does


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [None, 24000, 48000])
async def test_native_rate_stream_is_untouched_otherwise(requested) -> None:
    """Only a 16 kHz request triggers conversion; Core handles the rest."""
    audio = AudioStream()
    entity = _make_tts(barge_in=False, audio=audio)
    options = {} if requested is None else {"preferred_sample_rate": requested}
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(message_gen=_message_gen(), options=options)
    )
    assert await anext(response.data_gen) == streaming_wav_header(24000)
    await audio.add_chunk(b"\x01\x02\x03\x04")
    audio.finish()
    assert [chunk async for chunk in response.data_gen] == [b"\x01\x02\x03\x04"]


@pytest.mark.asyncio
async def test_buffered_24k_wav_is_resampled_for_16k_consumer() -> None:
    """A cached 24 kHz reply is converted for a consumer that asked for 16 kHz."""
    entity = _make_tts(barge_in=False, audio=AudioStream())
    store = TurnStore()
    pcm_24k = b"\x00\x10" * 300
    store.add_audio("-- gemini live --", pcm_to_wav(pcm_24k, 24000))
    entity.hass.data[DOMAIN][entity.entry.entry_id][GEMINI_TURN_STORE_KEY] = store
    response = await entity.async_stream_tts_audio(
        SimpleNamespace(
            message_gen=_message_gen(), options={"preferred_sample_rate": "16000"}
        )
    )
    data = b"".join([chunk async for chunk in response.data_gen])
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 200
