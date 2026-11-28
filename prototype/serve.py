from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from time import perf_counter_ns

import numpy as np

from kvcache import InvariantError, PagedKV, attention


class TinyModel:
    def __init__(self, seed, vocab_size, num_heads, head_dim):
        if min(vocab_size, num_heads, head_dim) <= 0:
            raise ValueError("model dimensions must be positive")
        self.vocab_size = vocab_size
        self.head_shape = (num_heads, head_dim)
        width = num_heads * head_dim
        rng = np.random.default_rng(seed)
        self.embedding = rng.standard_normal((vocab_size, width), dtype=np.float32)
        self.q, self.k, self.v, self.o, self.up, self.down = (
            rng.standard_normal((width, width), dtype=np.float32) / np.sqrt(np.float32(width))
            for _ in range(6)
        )
        self.lm_head = rng.standard_normal((width, vocab_size), dtype=np.float32)
        self.frequencies = np.linspace(0.02, 1, width, dtype=np.float32)

    def project(self, tokens, start):
        positions = np.arange(start, start + len(tokens), dtype=np.float32)
        x = self.embedding[tokens] + 0.1 * np.sin(positions[:, None] * self.frequencies)
        # Only the last query is needed to predict the next token.
        q = (x[-1] @ self.q).reshape(self.head_shape)
        k = (x @ self.k).reshape(-1, *self.head_shape)
        v = (x @ self.v).reshape(-1, *self.head_shape)
        return x[-1], q, k, v

    def predict(self, x, q, k, v):
        x = x + attention(q, k, v).ravel() @ self.o
        x = x + np.maximum(x @ self.up, 0) @ self.down
        return int(np.argmax(x @ self.lm_head))

    def dense_output(self, prompt, output_length):
        generated = []
        for _ in range(output_length):
            generated.append(self.predict(*self.project(prompt + generated, 0)))
        return generated


@dataclass(order=True)
class Request:
    arrival_step: int
    request_id: str
    prompt: list[int] = field(compare=False)
    output_length: int = field(compare=False)
    generated: list[int] = field(default_factory=list, init=False, compare=False)
    first_admit_step: int | None = field(default=None, init=False, compare=False)
    first_token_step: int | None = field(default=None, init=False, compare=False)
    finish_step: int | None = field(default=None, init=False, compare=False)
    evictions: int = field(default=0, init=False, compare=False)
    status: str = field(default="waiting", init=False, compare=False)

    @property
    def final_kv_length(self):
        return len(self.prompt) + self.output_length - 1


def decode(model, cache, request, tokens, step):
    key = request.request_id
    x, q, k, v = model.project(tokens, cache.length[key])
    if not cache.append(key, k, v):
        raise InvariantError(f"missing blocks for {key}")
    if not request.generated:
        request.first_token_step = step + 1
    request.generated.append(model.predict(x, q, *cache.read(key)))
    if len(request.generated) == request.output_length:
        request.finish_step = step + 1
        request.status = "completed"


def serve(model, inputs, num_blocks, block_size, batch_limit):
    if any(type(size) is not int or size <= 0 for size in (num_blocks, block_size, batch_limit)):
        raise ValueError("pool and batch sizes must be positive integers")
    requests = [Request(**spec) for spec in inputs]
    if not requests:
        raise ValueError("at least one request is required")
    for request in requests:
        if (not isinstance(request.request_id, str) or not request.request_id
                or type(request.arrival_step) is not int or request.arrival_step < 0
                or type(request.output_length) is not int or request.output_length <= 0
                or not isinstance(request.prompt, list) or not request.prompt
                or any(type(token) is not int or not 0 <= token < model.vocab_size
                       for token in request.prompt)):
            raise ValueError(f"invalid request {request.request_id}")
    if len({r.request_id for r in requests}) != len(requests):
        raise ValueError("request IDs must be unique")
    requests.sort()

    cache = PagedKV(num_blocks, block_size, *model.head_shape)
    cache.k.fill(0)
    cache.v.fill(0)
    pool_slots = num_blocks * block_size
    incoming = deque(requests)
    waiting, active, steps = [], [], []
    step = 0
    while incoming or waiting or active:
        started = perf_counter_ns()
        while incoming and incoming[0].arrival_step <= step:
            request = incoming.popleft()
            if request.final_kv_length > pool_slots:
                request.status = "too_large"
            else:
                heappush(waiting, request)

        # An active request needs another block only at a block boundary.
        growing = {r.request_id for r in active if cache.length[r.request_id] % block_size == 0}
        evicted = []
        while len(growing) > len(cache.free):
            victim = max(active)
            active.remove(victim)
            growing.discard(victim.request_id)
            cache.release(victim.request_id)
            victim.evictions += 1
            evicted.append(victim.request_id)
            heappush(waiting, victim)

        for request in active:
            decode(model, cache, request, request.generated[-1:], step)

        admission_no_space = 0
        while not evicted and waiting and len(active) < batch_limit:
            request = waiting[0]
            tokens = request.prompt + request.generated
            if len(tokens) > len(cache.free) * block_size:
                admission_no_space = 1
                break
            heappop(waiting)
            if request.first_admit_step is None:
                request.first_admit_step = step
            cache.allocate(request.request_id)
            decode(model, cache, request, tokens, step)
            active.append(request)

        cache.check()
        expected = {r.request_id: len(r.prompt) + len(r.generated) - 1 for r in active}
        if cache.length != expected:
            raise InvariantError("cache lengths do not match the current batch")
        used, allocated = cache.used(), cache.allocated()
        waste = sum(max(len(cache.tables[r.request_id]) * block_size - r.final_kv_length, 0)
                    for r in active)
        row = {
            "step": step,
            "batch": " ".join(r.request_id for r in active),
            "batch_size": len(active),
            "queue_len": len(waiting),
            "used_slots": used,
            "allocated_slots": allocated,
            "reserved_slots": allocated - used - waste,
            "waste_slots": waste,
            "free_slots": len(cache.free) * block_size,
            "admission_no_space": admission_no_space,
            "growth_failures": len(evicted),
            "evicted": " ".join(evicted),
        }
        for request in active:
            if request.status == "completed":
                cache.release(request.request_id)
        active = [r for r in active if r.status != "completed"]
        row["step_ns"] = perf_counter_ns() - started
        steps.append(row)
        step += 1

    cache.check()
    if cache.allocated():
        raise InvariantError("cache still allocated after the run")
    return steps, requests, cache.k.nbytes + cache.v.nbytes
