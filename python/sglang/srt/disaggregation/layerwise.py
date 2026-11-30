"""Layer-ready handoff between an eager Qwen prefill and its Mooncake worker."""

import threading
from queue import SimpleQueue

import torch


class LayerwiseChunk:
    def __init__(self, start_layer, end_layer, page_slice, slots):
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.page_slice = page_slice
        self._slots = slots
        self._events = SimpleQueue()
        self.worker = None
        self.done = threading.Event()
        self.complete = False

    def publish(self, layer_id, event):
        self._events.put((layer_id, event))

    def close(self, success):
        # A forward error must also wake the worker waiting for the next layer.
        self.complete = success
        self._events.put(None)

    def wait_layer(self, layer_id):
        item = self._events.get()
        if item is None or item[0] != layer_id:
            return False
        item[1].synchronize()
        return True

    def worker_finished(self):
        self._slots.release()
        self.done.set()


def prepare_chunks(batch, start_layer, end_layer):
    if not batch.layerwise_requests or torch.cuda.is_current_stream_capturing():
        return ()
    chunks = []
    offset = 0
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
    except BaseException:
        for chunk in chunks:
            chunk.close(False)
        raise
    return tuple(chunks)
