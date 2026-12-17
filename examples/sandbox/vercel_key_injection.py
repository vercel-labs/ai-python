"""Keep API keys out of a Vercel Sandbox with `NetworkPolicy` header injection.

Sets only a placeholder token inside the VM, then uses Vercel Sandbox egress
header transformation (`NetworkPolicyTransform`) to inject the real
`VERCEL_OIDC_TOKEN` on outbound requests to `ai-gateway.vercel.sh`.

Verifies inside the VM that:
- `AI_GATEWAY_API_KEY` equals the exact placeholder.
- No environment variable equals the real token (checked by SHA-256 digest
  so the real token never enters the VM).
- Requests to `ai-gateway.vercel.sh/v1/credits` return 200 with the rule and
  401 after the rule is removed.

Requires `ai[sandbox]` and Vercel credentials in the environment (load
`.env.local` from a linked project for `VERCEL_OIDC_TOKEN`, or set
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID` alongside
`VERCEL_OIDC_TOKEN`).

Run with:
    uv run examples/sandbox/vercel_key_injection.py
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import os
import pathlib
import time
from contextlib import suppress
from typing import Any

import ai
from ai import remote

REPO = pathlib.Path(__file__).resolve().parents[2]
PLACEHOLDER = "placeholder-not-a-secret"


@ai.tool
async def probe_egress(token_sha256: str) -> dict[str, Any]:
    """Check that the VM holds only the placeholder, then call AI Gateway."""
    import httpx2 as httpx  # noqa: PLC0415

    api_key = os.environ.get("AI_GATEWAY_API_KEY")
    env_matches = [
        k
        for k, v in os.environ.items()
        if hashlib.sha256(v.encode()).hexdigest() == token_sha256
    ]

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(
            "https://ai-gateway.vercel.sh/v1/credits",
            headers={"Authorization": f"Bearer {api_key}"},
        )

    return {
        "api_key_in_env": api_key,
        "exact_token_in_env": env_matches,
        "gateway_status": resp.status_code,
    }


async def main() -> None:
    import vercel.sandbox as vsb  # noqa: PLC0415

    real_oidc = os.environ["VERCEL_OIDC_TOKEN"]
    token_sha256 = hashlib.sha256(real_oidc.encode()).hexdigest()
    name = f"aipy-proto-key-inj-{int(time.time())}"

    policy = vsb.NetworkPolicy.custom(
        allow={
            "ai-gateway.vercel.sh": [
                vsb.NetworkPolicyRule(
                    transform=(
                        vsb.NetworkPolicyTransform(
                            headers={"Authorization": f"Bearer {real_oidc}"}
                        ),
                    )
                )
            ],
        }
    )

    box = await vsb.create_sandbox(
        name=name,
        persistent=False,
        execution_time_limit=300,
        env={"AI_GATEWAY_API_KEY": PLACEHOLDER},
    )
    try:
        async with (
            remote.VercelSandboxRunner(
                box,
                main_path=__file__,
                src_dir=REPO,
                env={
                    "AI_GATEWAY_API_KEY": PLACEHOLDER,
                    "UV_DYNAMIC_VERSIONING_BYPASS": (
                        importlib.metadata.version("ai")
                    ),
                },
            ) as r,
            remote.use_runner(r),
        ):
            await box.update(network_policy=policy)
            model1 = ai.testing.FakeModel(
                [
                    ai.user_message("probe with rule"),
                    ai.assistant_message(
                        "probing",
                        ai.testing.tool_call(
                            probe_egress, token_sha256=token_sha256
                        ),
                    ),
                    ai.assistant_message("done"),
                ]
            )
            async with remote.RemoteAgent(tools=[probe_egress]).run(
                model1, [ai.user_message("probe with rule")]
            ) as s1:
                async for _ in s1:
                    pass
            res_with = next(
                p.result for m in s1.messages for p in m.tool_results
            )
            print("with rule:", res_with)

            await box.update(network_policy=vsb.NetworkPolicy.allow_all())
            model2 = ai.testing.FakeModel(
                [
                    ai.user_message("probe without rule"),
                    ai.assistant_message(
                        "probing",
                        ai.testing.tool_call(
                            probe_egress, token_sha256=token_sha256
                        ),
                    ),
                    ai.assistant_message("done"),
                ]
            )
            async with remote.RemoteAgent(tools=[probe_egress]).run(
                model2, [ai.user_message("probe without rule")]
            ) as s2:
                async for _ in s2:
                    pass
            res_without = next(
                p.result for m in s2.messages for p in m.tool_results
            )
            print("without rule:", res_without)

            assert res_with["api_key_in_env"] == PLACEHOLDER
            assert res_with["exact_token_in_env"] == []
            assert res_with["gateway_status"] == 200
            assert res_without["gateway_status"] == 401
    finally:
        with suppress(Exception):
            await box.stop()
        with suppress(Exception):
            await box.destroy(delete_orphan_snapshots=True)


if __name__ == "__main__":
    asyncio.run(main())
