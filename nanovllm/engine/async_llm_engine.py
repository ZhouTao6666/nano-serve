import asyncio
import logging
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Thread
from typing import Any

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams
from time import perf_counter
import torch
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestOutput:
    request_id: int
    token_id: int | None
    text: str
    full_text: str
    finished: bool
    finish_reason: str | None = None
    error: str | None = None

    arrival_time: float | None = None
    admitted_time: float | None = None
    first_scheduled_time: float | None = None
    first_token_time: float | None = None
    token_time: float | None = None
    finished_time: float | None = None

    @property
    def server_timing(self) -> dict[str, float | None]:
        return {
            "arrival": self.arrival_time,
            "admitted": self.admitted_time,
            "first_scheduled": self.first_scheduled_time,
            "first_token": self.first_token_time,
            "token": self.token_time,
            "finished": self.finished_time,
        }


@dataclass
class _StreamState:
    loop: asyncio.AbstractEventLoop
    output_queue: asyncio.Queue
    token_ids: list[int] = field(default_factory=list)
    text: str = ""


@dataclass(frozen=True)
class _SubmitCommand:
    prompt: str | list[int]
    sampling_params: SamplingParams
    arrival_time: float
    loop: asyncio.AbstractEventLoop
    output_queue: asyncio.Queue
    result_future: asyncio.Future


@dataclass(frozen=True)
class _AbortCommand:
    request_id: int
    loop: asyncio.AbstractEventLoop
    result_future: asyncio.Future


@dataclass(frozen=True)
class _MetricsCommand:
    loop: asyncio.AbstractEventLoop
    result_future: asyncio.Future


@dataclass(frozen=True)
class _ShutdownCommand:
    loop: asyncio.AbstractEventLoop
    result_future: asyncio.Future


class AsyncLLMEngine:

    def __init__(self, model: str, **engine_kwargs):
        self.model = model
        self.engine_kwargs = engine_kwargs

        self._commands: Queue = Queue()
        self._thread: Thread | None = None
        self._started = False
        self._failure: BaseException | None = None
        self._output_queues: dict[int, asyncio.Queue] = {}

    @property
    def is_running(self) -> bool:
        return (
            self._started
            and self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def failure_message(self) -> str | None:
        if self._failure is None:
            return None
        return f"{type(self._failure).__name__}: {self._failure}"

    async def start(self):
        if self._started:
            return

        loop = asyncio.get_running_loop()
        ready_future = loop.create_future()
        self._failure = None

        self._thread = Thread(
            target=self._engine_loop,
            args=(loop, ready_future),
            name="nanovllm-engine",
            daemon=False,
        )
        self._thread.start()

        await ready_future
        self._started = True

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
        arrival_time: float | None = None,
    ) -> int:
        if not self.is_running:
            if self._failure is not None:
                raise RuntimeError(
                    "AsyncLLMEngine worker failed: "
                    f"{self.failure_message}"
                ) from self._failure
            raise RuntimeError("AsyncLLMEngine is not running")

        if arrival_time is None:
            arrival_time = perf_counter()

        loop = asyncio.get_running_loop()
        result_future = loop.create_future()
        output_queue = asyncio.Queue()

        self._commands.put(
            _SubmitCommand(
                prompt=prompt,
                sampling_params=sampling_params,
                arrival_time=arrival_time,
                loop=loop,
                output_queue=output_queue,
                result_future=result_future,
            )
        )

        request_id = await result_future
        self._output_queues[request_id] = output_queue
        return request_id

    async def stream(self, request_id: int):
        output_queue = self._output_queues.get(request_id)

        if output_queue is None:
            raise KeyError(f"Unknown request: {request_id}")

        completed = False

        try:
            while True:
                output = await output_queue.get()
                yield output

                if output.finished:
                    completed = True
                    break
        finally:
            self._output_queues.pop(request_id, None)

            if not completed and self.is_running:
                await self.abort_request(request_id)
        
    async def abort_request(self, request_id: int) -> bool:
        if not self.is_running:
            return False

        loop = asyncio.get_running_loop()
        result_future = loop.create_future()

        self._commands.put(
            _AbortCommand(
                request_id=request_id,
                loop=loop,
                result_future=result_future,
            )
        )

        return await result_future


    async def get_metrics(
        self,
    ) -> dict[str, int | float | str | bool | None]:
        if not self.is_running:
            return {
                "engine_running": False,
                "engine_error": self.failure_message,

                "enable_chunked_prefill": bool(
                    self.engine_kwargs.get(
                        "enable_chunked_prefill",
                        False,
                    )
                ),
                "prefill_chunk_size": int(
                    self.engine_kwargs.get(
                        "prefill_chunk_size",
                        256,
                    )
                ),

                "waiting_requests": 0,
                "running_requests": 0,

                "used_kv_blocks": 0,
                "free_kv_blocks": 0,
                "total_kv_blocks": 0,
                "kv_cache_usage": 0.0,

                "total_requests": 0,
                "completed_requests": 0,
                "total_aborts": 0,
                "total_preemptions": 0,

                "prefix_cache_hit_tokens": 0,
                "prefix_cache_prompt_tokens": 0,
                "prefix_cache_hit_rate": 0.0,

                "peak_waiting_requests": 0,
                "peak_running_requests": 0,
                "peak_used_kv_blocks": 0,

                "gpu_memory_allocated_mb": 0.0,
                "gpu_peak_memory_allocated_mb": 0.0,
            }

        loop = asyncio.get_running_loop()
        result_future = loop.create_future()

        self._commands.put(
            _MetricsCommand(
                loop=loop,
                result_future=result_future,
            )
        )

        return await result_future


    async def close(self):
        if self._thread is None:
            self._started = False
            return

        if self._thread.is_alive():
            loop = asyncio.get_running_loop()
            result_future = loop.create_future()

            self._commands.put(
                _ShutdownCommand(
                    loop=loop,
                    result_future=result_future,
                )
            )

            await result_future

        self._thread.join()

        self._thread = None
        self._started = False

    def _engine_loop(
        self,
        frontend_loop: asyncio.AbstractEventLoop,
        ready_future: asyncio.Future,
    ):
        engine = None
        streams: dict[int, _StreamState] = {}
        shutdown_command = None

        try:
            engine = LLMEngine(
                self.model,
                **self.engine_kwargs,
            )

            frontend_loop.call_soon_threadsafe(
                self._set_future_result,
                ready_future,
                None,
            )

            while True:
                if engine.is_finished():
                    command = self._commands.get()

                    if isinstance(command, _ShutdownCommand):
                        shutdown_command = command
                        break

                    self._handle_command(
                        engine,
                        streams,
                        command,
                    )
                    continue

                should_shutdown = False

                while True:
                    try:
                        command = self._commands.get_nowait()
                    except Empty:
                        break

                    if isinstance(command, _ShutdownCommand):
                        shutdown_command = command
                        should_shutdown = True
                        break

                    self._handle_command(
                        engine,
                        streams,
                        command,
                    )

                if should_shutdown:
                    break

                # An abort command may have removed the last active request.
                # Re-check before calling Scheduler.schedule(), which requires
                # at least one waiting or running sequence.
                if engine.is_finished():
                    continue

                for events, _, _ in (
                    engine.step_with_event_batches()
                ):
                    self._dispatch_events(
                        engine,
                        streams,
                        events,
                    )

        except Exception as exc:
            self._failure = exc
            logger.exception("AsyncLLMEngine worker crashed")

            if not ready_future.done():
                frontend_loop.call_soon_threadsafe(
                    self._set_future_exception,
                    ready_future,
                    exc,
                )
            else:
                self._fail_all_streams(streams, str(exc))

        finally:
            if engine is not None:
                for request_id, stream_state in list(streams.items()):
                    engine.abort_request(request_id)

                    output = RequestOutput(
                        request_id=request_id,
                        token_id=None,
                        text="",
                        full_text=stream_state.text,
                        finished=True,
                        finish_reason="shutdown",
                    )

                    stream_state.loop.call_soon_threadsafe(
                        stream_state.output_queue.put_nowait,
                        output,
                    )

                engine.exit()

            if shutdown_command is not None:
                shutdown_command.loop.call_soon_threadsafe(
                    self._set_future_result,
                    shutdown_command.result_future,
                    None,
                )

    def _dispatch_events(
        self,
        engine: LLMEngine,
        streams: dict[int, _StreamState],
        events,
    ):
        for event in events:
            stream_state = streams.get(
                event.seq_id
            )

            # 请求可能已经被取消。
            if stream_state is None:
                continue

            stream_state.token_ids.append(
                event.token_id
            )

            full_text = engine.tokenizer.decode(
                stream_state.token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            if full_text.startswith(
                stream_state.text
            ):
                text_delta = full_text[
                    len(stream_state.text):
                ]
            else:
                text_delta = full_text

            stream_state.text = full_text

            output = RequestOutput(
                request_id=event.seq_id,
                token_id=event.token_id,
                text=text_delta,
                full_text=full_text,
                finished=event.finished,
                finish_reason=(
                    event.finish_reason
                ),
                arrival_time=(
                    event.arrival_time
                ),
                admitted_time=(
                    event.admitted_time
                ),
                first_scheduled_time=(
                    event.first_scheduled_time
                ),
                first_token_time=(
                    event.first_token_time
                ),
                token_time=event.token_time,
                finished_time=(
                    event.finished_time
                ),
            )

            stream_state.loop.call_soon_threadsafe(
                stream_state.output_queue.put_nowait,
                output,
            )

            if event.finished:
                streams.pop(
                    event.seq_id,
                    None,
                )

    def _handle_command(
        self,
        engine: LLMEngine,
        streams: dict[int, _StreamState],
        command: Any,
    ):
        if isinstance(command, _SubmitCommand):
            try:
                request_id = engine.add_request(
                    command.prompt,
                    command.sampling_params,
                    arrival_time=command.arrival_time,
                )

                streams[request_id] = _StreamState(
                    loop=command.loop,
                    output_queue=command.output_queue,
                )

                command.loop.call_soon_threadsafe(
                    self._set_future_result,
                    command.result_future,
                    request_id,
                )
            except Exception as exc:
                command.loop.call_soon_threadsafe(
                    self._set_future_exception,
                    command.result_future,
                    exc,
                )
            return

        if isinstance(command, _AbortCommand):
            aborted = engine.abort_request(command.request_id)
            stream_state = streams.pop(command.request_id, None)

            if aborted and stream_state is not None:
                output = RequestOutput(
                    request_id=command.request_id,
                    token_id=None,
                    text="",
                    full_text=stream_state.text,
                    finished=True,
                    finish_reason="abort",
                )

                stream_state.loop.call_soon_threadsafe(
                    stream_state.output_queue.put_nowait,
                    output,
                )

            command.loop.call_soon_threadsafe(
                self._set_future_result,
                command.result_future,
                aborted,
            )
            return

        if isinstance(command, _MetricsCommand):
            scheduler = engine.scheduler
            block_manager = scheduler.block_manager

            used_kv_blocks = len(block_manager.used_block_ids)
            free_kv_blocks = len(block_manager.free_block_ids)
            total_kv_blocks = len(block_manager.blocks)

            kv_cache_usage = (
                used_kv_blocks / total_kv_blocks
                if total_kv_blocks > 0
                else 0.0
            )

            prefix_cache_hit_rate = (
                scheduler.prefix_cache_hit_tokens
                / scheduler.prefix_cache_prompt_tokens
                if scheduler.prefix_cache_prompt_tokens > 0
                else 0.0
            )

            metrics = {
                "engine_running": True,
                "engine_error": None,

                "enable_chunked_prefill": (
                    scheduler.enable_chunked_prefill
                ),
                "chunked_prefill_version": (
                    "v3" if getattr(scheduler, "mixed_execution", False) else "v2"
                ),
                "prefill_chunk_size": (
                    scheduler.prefill_chunk_size
                ),

                "waiting_requests": len(scheduler.waiting),
                "running_requests": len(scheduler.running),

                "used_kv_blocks": used_kv_blocks,
                "free_kv_blocks": free_kv_blocks,
                "total_kv_blocks": total_kv_blocks,
                "kv_cache_usage": kv_cache_usage,

                "total_requests": scheduler.total_requests,
                "completed_requests": scheduler.completed_requests,
                "total_aborts": scheduler.total_aborts,
                "total_preemptions": scheduler.total_preemptions,

                "prefix_cache_hit_tokens": (
                    scheduler.prefix_cache_hit_tokens
                ),
                "prefix_cache_prompt_tokens": (
                    scheduler.prefix_cache_prompt_tokens
                ),
                "prefix_cache_hit_rate": prefix_cache_hit_rate,

                "peak_waiting_requests": (
                    scheduler.peak_waiting_requests
                ),
                "peak_running_requests": (
                    scheduler.peak_running_requests
                ),
                "peak_used_kv_blocks": (
                    scheduler.peak_used_kv_blocks
                ),

                "gpu_memory_allocated_mb": (
                    torch.cuda.memory_allocated() / 1024**2
                ),
                "gpu_peak_memory_allocated_mb": (
                    torch.cuda.max_memory_allocated() / 1024**2
                ),
            }

            command.loop.call_soon_threadsafe(
                self._set_future_result,
                command.result_future,
                metrics,
            )
            return

        raise TypeError(
            f"Unsupported engine command: {type(command).__name__}"
        )

    @staticmethod
    def _set_future_result(
        future: asyncio.Future,
        result: Any,
    ):
        if not future.done():
            future.set_result(result)


    @staticmethod
    def _set_future_exception(
        future: asyncio.Future,
        exception: BaseException,
    ):
        if not future.done():
            future.set_exception(exception)


    @staticmethod
    def _fail_all_streams(
        streams: dict[int, _StreamState],
        message: str,
    ):
        for request_id, stream_state in streams.items():
            output = RequestOutput(
                request_id=request_id,
                token_id=None,
                text="",
                full_text=stream_state.text,
                finished=True,
                finish_reason="error",
                error=message,
            )

            stream_state.loop.call_soon_threadsafe(
                stream_state.output_queue.put_nowait,
                output,
            )
