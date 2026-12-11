import pytest

import ai
from ai.external import _jsonrpc
from ai.external.pi import wire
from ai.models.core.helpers import files
from ai.providers import history_utils
from ai.providers.ai_gateway.client import errors as gateway_errors


@pytest.mark.parametrize(
    ("error_class", "old_parent"),
    [
        (gateway_errors.GatewayError, Exception),
        (files.DownloadError, Exception),
        (_jsonrpc.JsonRpcError, Exception),
        (wire._CommandError, Exception),
        (history_utils.IntegrityError, ValueError),
    ],
)
def test_error_roots(
    error_class: type[Exception], old_parent: type[Exception]
) -> None:
    assert issubclass(error_class, ai.AIError)
    assert issubclass(error_class, old_parent)
    if error_class in (_jsonrpc.JsonRpcError, wire._CommandError):
        assert issubclass(error_class, ai.external.ExternalHarnessError)


def test_incomplete_response_export() -> None:
    assert (
        ai.ProviderIncompleteResponseError
        is ai.errors.ProviderIncompleteResponseError
    )
    assert "ProviderIncompleteResponseError" in ai.__all__
