"""Upload a file to xAI and reference it by file_id in a prompt."""

import asyncio
import os

import httpx2 as httpx

import ai

model = ai.get_model("xai:grok-4.7")

DOCUMENT_BYTES = b"Project codename: COBALT-7742\n"


async def main() -> None:
    if not model.provider.is_configured():
        print(f"[SKIP] {model.provider.name} provider is not configured")
        return

    api_key = model.provider.api_key or os.environ["XAI_API_KEY"]
    base_url = model.provider.base_url
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(base_url=base_url, headers=headers) as http:
        upload = await http.post(
            "/files",
            files={"file": ("notes.txt", DOCUMENT_BYTES, "text/plain")},
        )
        file_id = upload.raise_for_status().json()["id"]
        try:
            part = ai.messages.FilePart(
                data=b"",
                media_type="text/plain",
                provider_metadata={"xai": {"file_id": file_id}},
            )
            answer = await ai.generate(
                model,
                [
                    ai.user_message(
                        "What is the project codename? "
                        "Reply with the codename only.",
                        part,
                    )
                ],
            )
            print(answer.text)
        finally:
            await http.delete(f"/files/{file_id}")


if __name__ == "__main__":
    asyncio.run(main())
