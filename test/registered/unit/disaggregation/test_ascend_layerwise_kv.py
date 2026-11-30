import threading
import unittest
from collections import defaultdict
from contextlib import nullcontext
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from sglang.srt.disaggregation.ascend.conn import AscendKVManager, AscendKVSender
from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.layerwise import layerwise_forward
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class AscendLayerwiseTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.session = "decode:9000"
        mgr = self.mgr = object.__new__(AscendKVManager)
        # PP stage [2, 4) has K and V for both layers, index K and scale
        # only for layer 3, and two NextN entries registered as layer 4.
        src = [10_000 * (i + 1) for i in range(8)]
        dst = [100_000 * (i + 1) for i in range(14)]
        mgr.kv_args = SimpleNamespace(
            gpu_id=0,
            prefill_start_layer=2,
            prefill_end_layer=4,
            page_size=4,
            kv_data_ptrs=src,
            kv_layer_ids=[2, 3, 2, 3, 3, 3, 4, 4],
            kv_item_lens=[16, 16, 8, 8, 4, 2, 16, 8],
            num_draft_entries=2,
        )
        reg = self.reg = SimpleNamespace(
            mooncake_session_id=self.session,
            requires_dcp_relayout=False,
            dst_kv_ptrs=dst,
            dst_aux_ptrs=[],
            dst_state_data_ptrs=[],
            staging_base_ptr=0,
            dst_kv_layer_ids=[0, 1, 2, 3] * 2 + [1, 3] * 2 + [4, 4],
            dst_kv_item_lens=[16] * 4 + [8] * 4 + [4, 4, 2, 2, 16, 8],
            num_draft_entries=2,
            dst_attn_tp_size=4,
            dst_kv_item_len=16,
            dst_aux_item_lens=[],
        )
        self.log = Mock()
        mgr.engine = engine_writes(self.log.bulk)
        self.log.bulk.return_value = 0
        self.log.submit.return_value = 0
        mgr.engine.engine = SimpleNamespace(
            batch_transfer_async_write_submit=self.log.submit
        )
        attach_mooncake_transport(mgr, mgr.engine, kv=src, peer_kv=dst)
        mgr.layerwise_slots = threading.BoundedSemaphore(1)
        mgr.layerwise_storage = Mock()
        mgr._worker_streams = threading.local()
        mgr._worker_streams.stream = SimpleNamespace(
            wait_event=self.log.wait, synchronize=self.log.drain, npu_stream=42
        )
        mgr._peers[self.session] = mgr._import_peer(self.session, reg)
        mgr.decode_kv_args_table = {self.session: reg}
        peer = SimpleNamespace(
            room=1,
            mooncake_session_id=self.session,
            is_dummy=False,
            dst_kv_indices=np.array([99, 1, 2, 8], dtype=np.int32),
            dst_device_kv_indices=None,
            endpoint="decode",
            dst_port=9000,
            required_dst_info_num=1,
        )
        mgr.transfer_infos = {1: {self.session: peer}}
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.transfer_queues = [SimpleQueue()]
        mgr._transfer_workers = [threading.current_thread()]
        mgr.request_status = {1: KVPoll.WaitingForInput}
        mgr.session_lock = threading.Lock()
        mgr.state_layout_rejections = {}
        mgr.failed_sessions = set()
        mgr._staging_outstanding = defaultdict(int)
        mgr.enable_trace = mgr.enable_staging = (
            mgr.enable_deferred_decode_kv_release
        ) = False
        mgr.enable_custom_mem_pool = mgr.enable_all_cp_ranks_for_transfer = False
        mgr.kv_shard_state_peer_only = mgr.is_dummy_cp_rank = False
        mgr.is_mla_backend, mgr.is_hybrid_mla_backend = True, False
        mgr.kv_shard_size, mgr.pp_size, mgr.max_transfer_batch_indices = 1, 2, 0
        mgr._prefill_unique_rank = lambda: 0
        mgr._get_dsa_cache_transfer_skip_flags = lambda _: (False, False)
        mgr.validate_aux_buffers = Mock()
        mgr.send_aux = self.log.aux
        self.log.aux.return_value = 0
        mgr.conclude_transfer = self.log.finish
        sender = self.sender = object.__new__(AscendKVSender)
        vars(sender).update(
            kv_mgr=mgr,
            bootstrap_room=1,
            curr_idx=1,
            num_kv_indices=4,
            aux_index=0,
            conclude_state=None,
            trace_ctx=Mock(),
            _early_send_wait_event=None,
            _transfer_start_time=None,
            _transfer_num_kv_indices=0,
        )
        self.req = SimpleNamespace(
            disagg_kv_sender=sender,
            start_send_idx=8,
            disagg_decode_prefix_len=4,
            origin_input_ids=range(18),
            pending_bootstrap=False,
        )
        self.batch = SimpleNamespace(
            layerwise_requests=[(self.req, 8, 10)],
            layerwise_chunks=(),
            can_run_tbo=False,
            out_cache_loc=torch.tensor([20, 21, 22, 23, 24, 25, 26, 27, 36, 37]),
        )

    def run_worker(self):
        queue = self.mgr.transfer_queues[0]
        queue.put(None)
        with patch("sglang.srt.disaggregation.mooncake.conn.get_memory") as memory:
            memory.return_value.enable_unified_memory = False
            self.mgr.transfer_worker(queue, None)


class TestAscendLayerwiseKV(AscendLayerwiseTestCase):
    def test_target_then_draft_then_completion(self):
        # A skipped request still consumes its own positions in out_cache_loc.
        self.batch.layerwise_requests.insert(
            0, (SimpleNamespace(disagg_kv_sender=None), 0, 2)
        )
        self.batch.out_cache_loc = torch.cat(
            (torch.tensor([0, 1]), self.batch.out_cache_loc)
        )
        with patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"):
            with layerwise_forward(self.batch, 2, 4):
                (chunk,) = self.batch.layerwise_chunks
                self.assertEqual(chunk.page_slice, slice(1, 4))
                chunk.publish(2, "KV2")
                chunk.publish(3, "KV3")
        self.run_worker()
        self.assertTrue(chunk.done.is_set())
        # Contiguous source pages 5,6 go to 1,2. The last partial page 9
        # goes to page 8. All entries use their own registered page size.
        self.assertEqual(
            self.log.mock_calls,
            [
                call.wait("KV2"),
                call.submit(
                    self.session,
                    [10080, 10144, 30040, 30072],
                    [300016, 300128, 700008, 700064],
                    [32, 16, 16, 8],
                    42,
                ),
                call.wait("KV3"),
                call.submit(
                    self.session,
                    [20080, 20144, 40040, 40072, 50020, 50036, 60010, 60018],
                    [
                        400016,
                        400128,
                        800008,
                        800064,
                        1000004,
                        1000032,
                        1200002,
                        1200016,
                    ],
                    [32, 16, 16, 8, 8, 4, 4, 2],
                    42,
                ),
                call.drain(),
            ],
        )
        self.sender.send(np.array([5, 6, 9], dtype=np.int32))
        self.run_worker()
        self.log.bulk.assert_called_once_with(
            self.session,
            [
                (70080, 1300016, 32),
                (70144, 1300128, 16),
                (80040, 1400008, 16),
                (80072, 1400064, 8),
            ],
        )
        self.assertEqual(
            [c[0] for c in self.log.mock_calls[-3:]], ["bulk", "aux", "finish"]
        )
        self.assertEqual(self.mgr.send_counts(1), (2, 2))

    def test_nonfinal_chunk_defers_partial_page_and_reuses_events_for_replica(self):
        self.req.origin_input_ids = range(32)
        replica = "decode:9001"
        peer = self.mgr.transfer_infos[1][self.session]
        self.mgr.transfer_infos[1][replica] = SimpleNamespace(
            **{**vars(peer), "mooncake_session_id": replica}
        )
        reg = SimpleNamespace(**{**vars(self.reg), "mooncake_session_id": replica})
        self.mgr.decode_kv_args_table[replica] = reg
        self.mgr._peers[replica] = self.mgr._import_peer(replica, reg)
        with patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"):
            with layerwise_forward(self.batch, 2, 4):
                (chunk,) = self.batch.layerwise_chunks
                self.assertEqual(chunk.page_slice, slice(1, 3))
                chunk.publish(2, "first")
                chunk.publish(3, "second")
        recorded = self.mgr.layerwise_storage.record_network_transfer.call_args.kwargs
        self.assertEqual(recorded["pages"].tolist(), [5, 6])
        self.assertEqual(recorded["page_size"], 4)
        self.run_worker()
        self.assertEqual(
            self.log.wait.call_args_list, [call("first"), call("second")] * 2
        )
        self.assertEqual(
            [c.args[0] for c in self.log.submit.call_args_list],
            [self.session, self.session, replica, replica],
        )

    def test_forward_failure_and_native_failure_drain_submitted_writes(self):
        with patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                with layerwise_forward(self.batch, 2, 4):
                    (chunk,) = self.batch.layerwise_chunks
                    chunk.publish(2, "KV2")
                    raise RuntimeError("forward failed")
        self.assertFalse(chunk.complete)
        self.assertEqual(self.batch.layerwise_chunks, ())
        ids = np.array([5], dtype=np.int32)
        self.assertEqual(
            self.mgr._send_layerwise_kvcache(self.session, ids, ids, chunk), -1
        )
        self.log.drain.assert_called_once_with()
        self.log.submit.return_value = 7
        self.assertEqual(
            self.mgr._send_layerwise_kvcache(self.session, ids, ids, chunk), 7
        )
        self.assertEqual(self.log.drain.call_count, 2)

    def test_incompatible_registration_uses_bulk(self):
        self.reg.dst_kv_item_lens[9] *= 2
        self.mgr._peers[self.session] = self.mgr._import_peer(self.session, self.reg)
        with layerwise_forward(self.batch, 2, 4):
            self.assertFalse(self.batch.layerwise_chunks)
        self.assertTrue(self.mgr.transfer_queues[0].empty())

    def test_new_decode_registration_resends_target_and_draft(self):
        with patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"):
            with layerwise_forward(self.batch, 2, 4):
                (chunk,) = self.batch.layerwise_chunks
                chunk.publish(2, "KV2")
                chunk.publish(3, "KV3")
        self.run_worker()
        self.sender.send(np.array([5, 6, 9], dtype=np.int32))
        # Replace the registration after the scheduler queued the final send.
        reg = SimpleNamespace(**vars(self.reg))
        reg.dst_kv_ptrs = [addr + 100 for addr in reg.dst_kv_ptrs]
        self.mgr._peers[self.session] = self.mgr._import_peer(self.session, reg)
        self.mgr.decode_kv_args_table[self.session] = reg
        self.run_worker()
        rows = self.log.bulk.call_args.args[1]
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0], (10080, 300116, 32))
        self.assertEqual(rows[-1], (80072, 1400164, 8))

    def test_older_memfabric_and_dcp_use_bulk(self):
        self.mgr.dcp_size = 1
        with patch("sglang.srt.disaggregation.ascend.conn.get_parallel") as parallel:
            parallel.return_value.enable_dsa_cache_layer_split = False
            self.assertTrue(self.mgr._supports_layerwise(None))
            self.mgr.dcp_size = 2
            self.assertFalse(self.mgr._supports_layerwise(None))
            self.mgr.dcp_size = 1
            del self.mgr.engine.engine.batch_transfer_async_write_submit
            self.assertFalse(self.mgr._supports_layerwise(None))

    def test_glm_layer_publishes_after_attention_before_ffn(self):
        from sglang.srt.models import deepseek_v2

        ready = SimpleNamespace(record=self.log.record)
        self.batch.layerwise_chunks = (SimpleNamespace(publish=self.log.publish),)
        attention = Mock(side_effect=lambda **_: self.log.attention())
        attention.maybe_use_decode_attn_tp.return_value = nullcontext()
        attention.defer_cp_decode_attn_tp = False
        ffn = Mock()
        ffn.exit.return_value = nullcontext(Mock())
        layer = SimpleNamespace(
            layer_id=3,
            self_attn=attention,
            attn_boundary=Mock(),
            ffn_boundary=ffn,
            mlp=lambda *_: self.log.mlp(),
            _resolve_gfx95_quant_format=lambda: None,
        )
        with (
            patch.object(deepseek_v2, "_is_npu", True),
            patch.object(
                torch, "npu", SimpleNamespace(Event=lambda: ready), create=True
            ),
            patch.object(deepseek_v2, "get_attn_tp_context"),
            patch.object(deepseek_v2, "maybe_prefetch_next_full_attention_kv"),
        ):
            deepseek_v2.DeepseekV2DecoderLayer.forward(
                layer, torch.tensor([0]), torch.zeros(1), self.batch, None
            )
        self.assertEqual(
            self.log.mock_calls,
            [
                call.attention(),
                call.record(),
                call.publish(3, ready),
                call.mlp(),
            ],
        )

    def test_bulk_fallback_writes_all_registered_entries_before_completion(self):
        self.batch.can_run_tbo = True
        with layerwise_forward(self.batch, 2, 4):
            self.assertFalse(self.batch.layerwise_chunks)
        self.sender.send(np.array([5, 6, 9], dtype=np.int32))
        self.run_worker()
        self.log.submit.assert_not_called()
        self.assertEqual([c[0] for c in self.log.mock_calls], ["bulk", "aux", "finish"])
        rows = self.log.bulk.call_args.args[1]
        self.assertEqual(len(rows), 16)
        self.assertEqual(
            [dst for _, dst, _ in rows[::2]],
            [300016, 400016, 700008, 800008, 1000004, 1200002, 1300016, 1400008],
        )


class TestDeepSeekV4FlashLayerwiseKV(AscendLayerwiseTestCase):
    def configure_flash(self, with_c4=True):
        mgr, args, reg = self.mgr, self.mgr.kv_args, self.reg
        # PP-local [2, 5), decode has all six layers. C4 has three buffers
        # under its full page ID, plus two compressor rings indexed by SWA.
        args.mla_compression_ratios = [4, 128, 0, 4 if with_c4 else 0, 128, 4]
        args.prefill_end_layer = 5
        args.page_size = 128
        args.num_draft_entries = reg.num_draft_entries = 0
        args.kv_layer_ids = [3] * 3 if with_c4 else []
        args.kv_data_ptrs = [10000, 20000, 30000] if with_c4 else []
        args.kv_item_lens = [16, 8, 4] if with_c4 else []
        c4_ids = [i for i, r in enumerate(args.mla_compression_ratios) if r == 4]
        reg.dst_kv_layer_ids = c4_ids * 3
        reg.dst_kv_ptrs = [100000 * (j + 1) for j in range(len(c4_ids) * 3)]
        reg.dst_kv_item_lens = [n for n in [16, 8, 4] for _ in c4_ids]
        args.state_types = [
            StateType.SWA,
            StateType.DSV4_REQUEST_STATE,
            StateType.DSV4_C128,
            StateType.SWA,
        ]
        args.state_layer_ids = [[2, 3, 4] + ([3, 3] if with_c4 else []), [], [4], []]
        args.state_item_lens = [
            [32] * 3 + ([8, 4] if with_c4 else []),
            [12],
            [64],
            [24],
        ]
        reg.dst_state_layer_ids = [list(range(6)) + c4_ids * 2, [], [1, 4], []]
        reg.dst_state_item_lens = [
            [32] * 6 + [8] * len(c4_ids) + [4] * len(c4_ids),
            [12],
            [64, 64],
            [24],
        ]
        args.state_sub_pools = [None] * 4
        args.state_dim_per_tensor = reg.dst_state_dim_per_tensor = [
            [] for _ in range(4)
        ]

        def pointers(lens, base):
            return [
                [base * (i + 1) + 10000 * j for j in range(len(sizes))]
                for i, sizes in enumerate(lens)
            ]

        args.state_data_ptrs = pointers(args.state_item_lens, 1000000)
        reg.dst_state_data_ptrs = pointers(reg.dst_state_item_lens, 10000000)
        mgr.attn_tp_size = reg.dst_attn_tp_size
        mgr.state_strides_validated = {self.session}
        self.sender._transfer_num_state_indices = 0
        attach_mooncake_transport(
            mgr,
            mgr.engine,
            kv=args.kv_data_ptrs,
            state=args.state_data_ptrs,
            peer_kv=reg.dst_kv_ptrs,
            peer_state=reg.dst_state_data_ptrs,
        )
        mgr._peers[self.session] = mgr._import_peer(self.session, reg)
        self.peer = mgr.transfer_infos[1][self.session]
        self.peer.dst_state_indices = [[91, 92], [27], [31], [91, 92]]
        self.src_state = [[7, 8], [11], [17], [7, 8]]
        self.full_pages = np.array([5, 6, 9], dtype=np.int32)
        self.req.kv = SimpleNamespace(req_pool_idx=0)
        self.req.disagg_decode_prefix_len = 256
        self.req.start_send_idx = 384
        self.req.origin_input_ids = range(642)
        mgr.layerwise_storage.resume_units.return_value.unit_ids = torch.tensor([7, 8])
        mgr.layerwise_storage.requests = SimpleNamespace(
            c128_page_size=2, req_to_c128_sidecar=torch.tensor([[99, 17, 0]])
        )
        self.batch.layerwise_requests = [(self.req, 384, 258)]
        self.batch.out_cache_loc = torch.cat(
            (torch.arange(640, 896), torch.arange(1152, 1154))
        )

    def run_early(self):
        with patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"):
            with layerwise_forward(self.batch, 2, 5):
                (chunk,) = self.batch.layerwise_chunks
                for layer in range(2, 5):
                    chunk.publish(layer, layer)
        self.run_worker()
        return chunk

    def finish(self):
        self.sender.send(self.full_pages, self.src_state)
        self.run_worker()
        self.assertEqual([c[0] for c in self.log.mock_calls[-2:]], ["aux", "finish"])
        return [row for c in self.log.bulk.call_args_list for row in c.args[1]]

    def test_wire_writes_match_bulk_including_nextn_and_request_state(self):
        self.configure_flash()
        baseline = self.finish()
        self.log.reset_mock()
        self.sender.curr_idx = 1
        self.run_early()
        self.assertEqual(self.log.wait.call_args_list, [call(2), call(3), call(4)])
        self.log.aux.assert_not_called()
        early = [list(zip(*c.args[1:4])) for c in self.log.submit.call_args_list]
        # Layers are SWA only, C4 with its index and rings, and C128 plus SWA.
        self.assertEqual([len(writes) for writes in early], [1, 9, 2])
        self.assertIn((3000000 + 17 * 64, 30010000 + 31 * 64, 64), early[2])
        final = self.finish()
        self.assertEqual(final, [(2000132, 20000324, 12), (4000168, 40002184, 48)])
        self.assertCountEqual(
            baseline, [row for writes in early for row in writes] + final
        )

    def test_stage_without_c4_can_send_swa_and_c128(self):
        self.configure_flash(with_c4=False)
        self.run_early()
        self.assertEqual(self.log.submit.call_count, 3)
        self.assertEqual(len(self.finish()), 2)

    def test_model_forward_opens_and_closes_the_pp_stage_chunk(self):
        from sglang.srt.models import deepseek_v4

        self.configure_flash()

        def forward_impl(input_ids, positions, batch, embeds, pp_proxy):
            (chunk,) = batch.layerwise_chunks
            for layer in range(2, 5):
                chunk.publish(layer, layer)
            return chunk

        model = SimpleNamespace(start_layer=2, end_layer=5, _forward_impl=forward_impl)
        with (
            patch.object(deepseek_v4, "_is_npu", True),
            patch.object(deepseek_v4, "_is_cuda", False),
            patch("sglang.srt.disaggregation.mooncake.conn.create_device_event"),
        ):
            chunk = deepseek_v4.DeepseekV4Model.forward(model, None, None, self.batch)
        self.assertTrue(chunk.complete)
        self.assertEqual(self.batch.layerwise_chunks, ())
        self.run_worker()
        self.assertEqual(self.log.submit.call_count, 3)

    def test_nonfinal_chunk_sends_only_finished_c4_pages(self):
        self.configure_flash()
        self.req.origin_input_ids = range(900)
        chunk = self.run_early()
        self.assertEqual(chunk.page_slice, slice(1, 3))
        self.mgr.layerwise_storage.resume_units.assert_not_called()
        self.assertEqual(self.log.wait.call_args_list, [call(3)])
        writes = self.log.submit.call_args.args
        self.assertEqual(
            writes[1:4], ([10080, 20040, 30020], [200016, 500008, 800004], [32, 16, 8])
        )

    def test_changed_or_unpaired_state_uses_final_payload(self):
        self.configure_flash()
        self.peer.dst_state_indices[0] = [91]
        self.run_early()
        self.src_state[2] = [23]
        final = self.finish()
        self.assertEqual(
            len(final), 8
        )  # five SWA entries, C128, request state, draft SWA
        self.assertIn((3000000 + 23 * 64, 30010000 + 31 * 64, 64), final)

    def test_new_registration_rewrites_main_and_all_state(self):
        self.configure_flash()
        self.run_early()
        reg = SimpleNamespace(**vars(self.reg))
        reg.dst_state_data_ptrs = [
            [p + 500 for p in component] for component in reg.dst_state_data_ptrs
        ]
        self.mgr.decode_kv_args_table[self.session] = reg
        self.mgr._peers[self.session] = self.mgr._import_peer(self.session, reg)
        final = self.finish()
        self.assertEqual(
            len(final), 14
        )  # six C4 ranges, five SWA, C128, request state, draft
        self.assertIn((3000000 + 17 * 64, 30010500 + 31 * 64, 64), final)

    def test_partial_state_send_drains_before_reporting_failure(self):
        self.configure_flash(with_c4=False)
        self.mgr.session_failures = defaultdict(int)
        self.mgr.conclude_failure = self.log.failure
        self.log.submit.side_effect = [0, 7]
        chunk = self.run_early()
        self.assertFalse(chunk.covers(self.peer, self.reg))
        self.assertFalse(chunk.sent_state)
        self.assertTrue(chunk.done.is_set())
        self.assertEqual([c[0] for c in self.log.mock_calls[-2:]], ["drain", "failure"])
        self.log.finish.assert_not_called()

    def test_incompatible_state_registration_uses_bulk(self):
        self.configure_flash()
        self.reg.dst_state_item_lens[2][1] += 8
        self.mgr._peers[self.session] = self.mgr._import_peer(self.session, self.reg)
        with layerwise_forward(self.batch, 2, 5):
            self.assertFalse(self.batch.layerwise_chunks)
        self.mgr.layerwise_storage.resume_units.assert_not_called()


if __name__ == "__main__":
    unittest.main()
