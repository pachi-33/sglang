"""Layer-ready handoff between eager prefill and the KV transfer worker."""

import threading
from contextlib import contextmanager, nullcontext
from queue import SimpleQueue

import torch

from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.utils.device import is_device_stream_capturing


class LayerwiseChunk:
    # Only the final chunk of a model with independently paged state sets this.
    state_pages = None

    def __init__(self, start_layer, end_layer, page_slice, slots):
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.page_slice = page_slice
        self._slots = slots
        self._events = SimpleQueue()
        self._ready = []
        self._sent_to = {}
        self.worker = None
        self.done = threading.Event()
        self.complete = False

    def publish(self, layer_id, event):
        self._events.put((layer_id, event))

    def close(self, success):
        # A forward error must also wake the worker waiting for the next layer.
        self.complete = success
        self._events.put(None)

    def wait_layer(self, layer_id, stream=None):
        # The worker visits each real decode peer in turn. Retain events so
        # replicated MLA peers can all wait on the same producer.
        offset = layer_id - self.start_layer
        if not self.start_layer <= layer_id < self.end_layer:
            return False
        while offset >= len(self._ready):
            item = self._events.get()
            if item is None or item[0] != self.start_layer + len(self._ready):
                self._events.put(None)
                return False
            self._ready.append(item[1])
        event = self._ready[offset]
        if stream is None:
            event.synchronize()
        else:
            stream.wait_event(event)
        return True

    def worker_finished(self):
        self._slots.release()
        self.done.set()

    def mark_sent(self, dest, registration):
        self._sent_to[dest.mooncake_session_id] = (dest, registration)

    def covers(self, dest, registration):
        # A retried bootstrap or re-registration can replace the page indices
        # or the buffer addresses between this send and the final chunk.
        previous = self._sent_to.get(dest.mooncake_session_id)
        return (
            previous is not None and previous[0] is dest and previous[1] is registration
        )


def publish_npu_layer_ready(chunks, layer_id):
    ready = torch.npu.Event()
    ready.record()
    for chunk in chunks:
        chunk.publish(layer_id, ready)


def layerwise_forward(batch, start_layer, end_layer):
    if (
        not batch.layerwise_requests
        or batch.can_run_tbo
        or torch.compiler.is_compiling()
        or is_in_prefill_graph_scope()
        or is_device_stream_capturing(batch.out_cache_loc.device)
    ):
        return nullcontext()
    return _publish_chunks(batch, start_layer, end_layer)


@contextmanager
def _publish_chunks(batch, start_layer, end_layer):
    chunks = []
    offset = 0
    success = False
    try:
        for req, prefix, length in batch.layerwise_requests:
            begin = getattr(req.disagg_kv_sender, "begin_layerwise", None)
            if begin is not None and not req.pending_bootstrap:
                chunk = begin(
                    req,
                    prefix,
                    length,
                    batch.out_cache_loc[offset : offset + length],
                    start_layer,
                    end_layer,
                )
                if chunk is not None:
                    chunks.append(chunk)
            offset += length
        batch.layerwise_chunks = tuple(chunks)
        yield
        success = True
    finally:
        for chunk in chunks:
            chunk.close(success)
        batch.layerwise_chunks = ()
