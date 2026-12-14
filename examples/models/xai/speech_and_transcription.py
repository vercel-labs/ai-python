"""xAI speech synthesis (/tts) and transcription (/stt) round trip."""

import asyncio

import ai

tts_model = ai.get_model("xai:tts")
stt_model = ai.get_model("xai:stt")


async def main() -> None:
    if not tts_model.provider.is_configured():
        print(f"[SKIP] {tts_model.provider.name} provider is not configured")
        return

    speech = await ai.ops.generate_audio(
        tts_model,
        "Hello from xAI. The verification number is forty-two.",
        params=ai.ops.AudioParams(
            voice="eve",
            language="en",
            output_format="wav",
            provider_options={"xai": {"sample_rate": 24000}},
        ),
    )
    audio_part = speech.value[0]
    size = len(audio_part.data) if isinstance(audio_part.data, bytes) else 0
    print(f"Synthesized {audio_part.media_type} ({size} bytes)")

    transcript = await ai.ops.transcribe(
        stt_model,
        audio_part,
        params=ai.ops.TranscribeParams(
            provider_options={"xai": {"language": "en", "format": True}}
        ),
    )
    print(f"Transcript: {transcript.value.text}")
    print(
        f"Language: {transcript.value.language}, "
        f"Duration: {transcript.value.duration_seconds}s"
    )


if __name__ == "__main__":
    asyncio.run(main())
