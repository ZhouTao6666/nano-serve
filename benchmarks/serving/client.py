import json
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import httpx


@dataclass
class RequestResult:
    # 请求在 benchmark 中的编号。
    request_index: int

    # 输入 prompt 的 token 数。
    input_tokens: int

    # 希望服务端最多生成多少个 token。
    requested_output_tokens: int

    # 请求是否成功完成。
    success: bool = False

    # HTTP 状态码，例如 200、400、500。
    status_code: int | None = None

    # 请求失败时保存异常信息。
    error: str | None = None

    # 客户端开始发送请求的时刻。
    t_arrival: float | None = None

    # 客户端收到 HTTP 响应头的时刻。
    t_response_headers: float | None = None

    # 每个输出 token 到达客户端的时刻。
    token_timestamps: list[float] = field(default_factory=list)

    # 整个 SSE 流结束的时刻。
    t_finished: float | None = None

    # 实际收到的输出 token 数。
    output_tokens: int = 0

    # 服务端返回的请求 ID。
    request_id: str | None = None

    # stop、length 等结束原因。
    finish_reason: str | None = None

    # 服务端记录的 arrival、admitted 等时间点。
    server_timing: dict[str, Any] | None = None

    @property
    def ttft_ms(self) -> float | None:
        """Time To First Token，单位为毫秒。"""
        if self.t_arrival is None:
            return None

        if not self.token_timestamps:
            return None

        return (
            self.token_timestamps[0] - self.t_arrival
        ) * 1000

    @property
    def e2e_ms(self) -> float | None:
        """端到端请求延迟，单位为毫秒。"""
        if self.t_arrival is None or self.t_finished is None:
            return None

        return (
            self.t_finished - self.t_arrival
        ) * 1000

    @property
    def tpot_ms(self) -> float | None:
        """平均每个输出 token 的生成时间，单位为毫秒。"""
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
        """相邻两个输出 token 的到达间隔，单位为毫秒。"""
        return [
            (current - previous) * 1000
            for previous, current in zip(
                self.token_timestamps,
                self.token_timestamps[1:],
            )
        ]


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    request_index: int,
    prompt: str | list[int],
    input_tokens: int,
    output_tokens: int,
) -> RequestResult:
    """发送一个流式 completion 请求并记录时间线。"""

    result = RequestResult(
        request_index=request_index,
        input_tokens=input_tokens,
        requested_output_tokens=output_tokens,
    )

    payload = {
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": output_tokens,
        "stream": True,
    }

    # 这个时间点必须在真正发送 HTTP 请求之前记录。
    result.t_arrival = perf_counter()

    # 用来确认是否正常收到了服务端的 [DONE]。
    saw_done = False

    try:
        async with client.stream(
            method="POST",
            url=url,
            json=payload,
            timeout=None,
        ) as response:
            result.status_code = response.status_code

            # 进入上下文时，HTTP 响应头已经到达。
            result.t_response_headers = perf_counter()

            # 如果是 400、500 等状态码，在这里抛出异常。
            response.raise_for_status()

            async for line in response.aiter_lines():
                # SSE 中可能存在空行，或者其他非 data 行。
                if not line.startswith("data: "):
                    continue

                data = line[len("data: "):]

                if data == "[DONE]":
                    saw_done = True
                    break

                chunk = json.loads(data)

                # 如果服务端通过 SSE 返回错误信息。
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

                # 只要收到了一个有效 choices chunk，
                # 就认为一个 token 到达客户端。
                token_time = perf_counter()

                result.token_timestamps.append(token_time)
                result.output_tokens += 1

                result.request_id = chunk.get("id")

                choice = choices[0]
                finish_reason = choice.get("finish_reason")

                # 前面的 chunk 一般为 None，最后一个 chunk
                # 才会出现 stop 或 length。
                if finish_reason is not None:
                    result.finish_reason = finish_reason

                metadata = chunk.get("nanovllm")

                if metadata is not None:
                    server_timing = metadata.get("server_timing")

                    if server_timing is not None:
                        # 每个 token 都会返回一份时间线。
                        # 最后一个 token 的数据最完整，
                        # 因此可以直接不断覆盖。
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