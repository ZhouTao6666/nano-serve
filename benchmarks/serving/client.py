import json
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import httpx


@dataclass
class RequestResult:
    # Request index within this benchmark run.
    request_index: int

    # Number of input prompt tokens.
    input_tokens: int

    # Maximum number of tokens requested from the server.
    requested_output_tokens: int

    # Whether the request completed successfully.
    success: bool = False

    # HTTP status code, such as 200, 400, or 500.
    status_code: int | None = None

    # Error details when the request fails.
    error: str | None = None

    # Time at which the client starts sending the request.
    t_arrival: float | None = None

    # Time at which the client receives the response headers.
    t_response_headers: float | None = None

    # Client-side arrival time of every output token.
    token_timestamps: list[float] = field(default_factory=list)

    # Time at which the SSE stream finishes.
    t_finished: float | None = None

    # Number of output tokens actually received.
    output_tokens: int = 0

    # Exact generated IDs, for cross-mode correctness checks under load.
    token_ids: list[int] = field(default_factory=list)

    # Request ID returned by the server.
    request_id: str | None = None

    # Finish reason, such as stop or length.
    finish_reason: str | None = None

    # Server-side timing fields such as arrival and admitted.
    server_timing: dict[str, Any] | None = None

    @property
    def ttft_ms(self) -> float | None:
        """Return time to first token in milliseconds."""
        if self.t_arrival is None:
            return None

        if not self.token_timestamps:
            return None

        return (
            self.token_timestamps[0] - self.t_arrival
        ) * 1000

    @property
    def e2e_ms(self) -> float | None:
        """Return end-to-end request latency in milliseconds."""
        if self.t_arrival is None or self.t_finished is None:
            return None

        return (
            self.t_finished - self.t_arrival
        ) * 1000

    @property
    def tpot_ms(self) -> float | None:
        """Return average time per output token in milliseconds."""
        if len(self.token_timestamps) <= 1:
            return None

        return (
            (
                self.token_timestamps[-1]
                - self.token_timestamps[0]
            )
            * 1000
            / (len(self.token_timestamps) - 1)
        )

    @property
    def itl_ms(self) -> list[float]:
        """Return inter-token latencies in milliseconds."""
        return [
            (current - previous) * 1000
            for previous, current in zip(
                self.token_timestamps,
                self.token_timestamps[1:],
            )
        ]


async def iter_sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    # SSE framing uses CR/LF. Unicode separators inside JSON strings are data.
    pending = ""
    async for chunk in response.aiter_text():
        pending += chunk
        # Hold a trailing CR in case its LF arrives in the next network chunk.
        trailing_cr = "\r" if pending.endswith("\r") else ""
        text = pending[:-1] if trailing_cr else pending
        lines = re.split(r"\r\n|[\r\n]", text)
        pending = lines.pop() + trailing_cr
        for line in lines:
            yield line
    if pending:
        yield pending.removesuffix("\r")


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    request_index: int,
    prompt: str | list[int],
    input_tokens: int,
    output_tokens: int,
    ignore_eos: bool = False,
    on_first_token: Callable[[], None] | None = None,
) -> RequestResult:
    """Send one streaming completion request and record its timeline."""

    result = RequestResult(
        request_index=request_index,
        input_tokens=input_tokens,
        requested_output_tokens=output_tokens,
    )

    payload = {
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": output_tokens,
        "ignore_eos": ignore_eos,
        "stream": True,
    }

    # Record arrival immediately before starting the HTTP request.
    result.t_arrival = perf_counter()

    # Track whether the server terminates the stream normally.
    saw_done = False

    try:
        async with client.stream(
            method="POST",
            url=url,
            json=payload,
            timeout=None,
        ) as response:
            result.status_code = response.status_code

            # Response headers are available after entering this context.
            result.t_response_headers = perf_counter()

            # Raise for HTTP errors such as 400 or 500.
            response.raise_for_status()

            async for line in iter_sse_lines(response):
                # Ignore blank and non-data SSE lines.
                if not line.startswith("data: "):
                    continue

                data = line[len("data: "):]

                if data == "[DONE]":
                    saw_done = True
                    break

                chunk = json.loads(data)

                # Handle errors delivered inside the SSE stream.
                if "error" in chunk:
                    error = chunk["error"]
                    message = error.get(
                        "message",
                        "unknown server error",
                    )
                    raise RuntimeError(message)

                choices = chunk.get("choices", [])

                if not choices:
                    continue

                # Every valid choices chunk represents one received token.
                token_time = perf_counter()

                result.token_timestamps.append(token_time)
                result.output_tokens += 1

                if result.output_tokens == 1 and on_first_token is not None:
                    on_first_token()

                result.request_id = chunk.get("id")

                choice = choices[0]
                finish_reason = choice.get("finish_reason")

                # Usually only the last chunk contains a finish reason.
                if finish_reason is not None:
                    result.finish_reason = finish_reason

                metadata = chunk.get("nanovllm")

                if metadata is not None:
                    token_id = metadata.get("token_id")
                    if token_id is not None:
                        result.token_ids.append(token_id)
                    server_timing = metadata.get("server_timing")

                    if server_timing is not None:
                        # The final token contains the most complete timing
                        # information, so overwrite this on every chunk.
                        result.server_timing = server_timing

        result.t_finished = perf_counter()

        if not saw_done:
            result.error = (
                "SSE connection closed before receiving [DONE]"
            )
            return result

        result.success = True

    except Exception as exc:
        result.t_finished = perf_counter()
        result.error = f"{type(exc).__name__}: {exc}"

    return result
