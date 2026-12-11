"""Structured output through xAI."""

import asyncio

import pydantic

import ai


class CountryInfo(pydantic.BaseModel):
    country: str
    capital: str
    official_languages: list[str]


model = ai.get_model("xai:grok-4.7")
messages = [ai.user_message("Return structured information about Switzerland.")]


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    async with ai.stream(model, messages, output_type=CountryInfo) as s:
        async for event in s:
            if isinstance(event, ai.events.TextDelta):
                print(event.chunk, end="", flush=True)
    print()

    info = s.output
    print(f"\nParsed: {info.country} -> {info.capital}")
    print(f"Languages: {', '.join(info.official_languages)}")


if __name__ == "__main__":
    asyncio.run(main())
