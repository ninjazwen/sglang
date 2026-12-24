"""Codec staging integration with SGLang's Mooncake PD path.

The codec data plane rides the ``mooncake`` transfer backend: same stock
handshake, same staging control plane, only the KV wire differs. With
``--pd-data-plane codec-staging``, ``get_kv_class`` swaps the prefill
MANAGER/SENDER for ``CodecStagingKVManager`` / ``CodecStagingKVSender``;
``CodecStagingDataPlane`` maps stock staging grants to codec pack addresses.
"""

from __future__ import annotations

import logging
import os
import threading
import time

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.codec.pack import HEADER_SIZE
from sglang.srt.disaggregation.codec.service import CodecService
from sglang.srt.disaggregation.codec.session import session_config_from_fields
from sglang.srt.disaggregation.codec.sink import MooncakeSink
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVSender,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg
from sglang.srt.utils.network import get_local_ip_auto

logger = logging.getLogger(__name__)


class CodecStagingKVManager(MooncakeKVManager):
    """Mooncake manager that keeps the stock staging control plane and
    writes codec frames into the staging range granted by STAGING_RSP.

    STAGING_REQ/RSP allocation, watermark readiness/backpressure,
    CHUNK_READY and release_room stay stock; only the per-chunk transfer
    action changes from gather+bulk RDMA to a codec submission whose packs
    land sequentially inside ``staging_base_ptr + offset``.
    """

    codec = None

    def __init__(self, *args, **kwargs):
        if not envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            raise RuntimeError(
                "--pd-data-plane codec-staging requires "
                "SGLANG_DISAGG_STAGING_BUFFER=1")
        self._room_source_slots: dict = {}
        # Staging backpressure observability: the transfer worker re-queues
        # a chunk when the watermark is not ready (1ms wait per defer).
        # Counters surface in the log for the stress harness.
        self._staging_defers = 0
        # room -> monotonic time of the first unready defer; bounds how
        # long a room may loop on a staging allocation that never lands.
        self._staging_defer_since = {}
        self._staging_defer_wait_s = 0.0
        super().__init__(*args, **kwargs)
        self.codec = None

    def bind_kv_source(self, *, kv_pool, req_to_token_pool, hf_text_config):
        if self.codec is not None:
            return
        contract = get_disagg().pd_contract
        if contract is None:
            raise RuntimeError(
                "--pd-data-plane codec-staging requires --pd-config")
        fields = contract.fields
        page_size = int(kv_pool.page_size)
        integrity = fields.integrity
        session_config = session_config_from_fields(
            fields,
            contract_hash=bytes.fromhex(contract.contract_hash())[:16],
            # codec-staging always stamps the payload CRC32C so decode can
            # verify each component's bytes on receive.
            payload_crc32c=True,
            page_size=page_size,
        )
        service = CodecService.create(
            session_config,
            hf_text_config,
            kv_pool,
            req_to_token_pool.req_to_token,
            page_size,
            mamba_index_map=getattr(
                req_to_token_pool, "req_index_to_mamba_index_mapping", None),
            mamba_translate=getattr(
                req_to_token_pool, "translate_mamba_indices", None),
        )
        self.codec = CodecStagingDataPlane(self, service)

    def _prefetch_staging_reqs(self, room: int):
        """Send STAGING_REQ for every chunk before the forward.

        Stock bails for MLA (kv_buffer_tensors unset) and only requests
        staging when the decode TP differs. codec-staging needs the grant for
        every chunk regardless of TP, because the codec frames land in the
        granted range.
        """
        if not self.enable_staging or not self.transfer_infos.get(room):
            return
        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )
        from sglang.srt.runtime_context import get_schedule

        prefetch_staging_reqs(
            room,
            self.transfer_infos,
            {"page_size": int(self.kv_args.page_size)},
            get_schedule().chunked_prefill_size,
            self._staging_ctx.prefetch_requested,
            self._staging_ctx.prefetch_sockets,
            requester_pp_rank=self.pp_rank,
        )

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk,
        req,
        target_info,
        chunked_dst_kv_indice,
        executor,
        queue,
    ):
        """Stock readiness/backpressure; codec packs into the granted range.

        Delivery is synchronous per chunk: CHUNK_READY is sent only after
        every pack of this chunk has settled, so the stock staging
        outstanding counter and the final Success keep their ordering.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            StagingAllocator,
        )
        from sglang.srt.disaggregation.common.staging_handler import (
            STAGING_WATERMARK_WAIT_S,
        )

        # The request may have been aborted/failed while the chunk sat in
        # the staging queue; never re-enqueue a dead room (a failed room
        # waiting on a grant it will never get would defer forever).
        if (
            kv_chunk.room not in self.request_status
            or self.check_status(kv_chunk.room) == KVPoll.Failed
        ):
            return (-1, False)

        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req,
            kv_chunk.index_slice.start,
            len(kv_chunk.prefill_kv_indices),
        )
        if not ready:
            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                logger.warning_once(
                    "[CodecStaging] a chunk exceeds the staging ring; failing "
                    "affected requests. Increase "
                    "SGLANG_DISAGG_STAGING_POOL_SIZE_MB or reduce "
                    "chunked_prefill_size."
                )
                return (-1, False)
            now = time.monotonic()
            since = self._staging_defer_since.setdefault(kv_chunk.room, now)
            defer_fail_s = envs.SGLANG_DISAGG_STAGING_DEFER_FAIL_S.get()
            if defer_fail_s > 0 and now - since >= defer_fail_s:
                self._staging_defer_since.pop(kv_chunk.room, None)
                logger.error(
                    "[CodecStaging] staging unready for room=%s after %.1fs "
                    "(offset=%s); failing the room instead of deferring "
                    "indefinitely (SGLANG_DISAGG_STAGING_DEFER_FAIL_S=%.0fs)",
                    kv_chunk.room, now - since, c_offset, defer_fail_s,
                )
                self.conclude_failure(
                    bootstrap_room=kv_chunk.room,
                    failure_reason=(
                        "codec staging allocation did not complete within "
                        f"{now - since:.1f}s (offset={c_offset})"
                    ),
                )
                return (-1, False)
            with self._staging_ctx.watermark_cv:
                self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
            self._staging_defers += 1
            self._staging_defer_wait_s += STAGING_WATERMARK_WAIT_S
            # offset < 0 means the STAGING_RSP allocation is not applied yet
            # (a different cause from a genuine watermark wait); log every
            # 100th to avoid flooding while a room stalls.
            if self._staging_defers % 100 == 1:
                cause = (
                    "staging allocation pending (offset=%d)" % c_offset
                    if c_offset < 0
                    else "watermark not ready"
                )
                logger.info(
                    "codec staging defer #%d room=%s cumulative_wait=%.3fs "
                    "(%s; chunk requeued)",
                    self._staging_defers, kv_chunk.room,
                    self._staging_defer_wait_s, cause,
                )
            queue.put(kv_chunk)
            return (-1, True)

        self._staging_defer_since.pop(kv_chunk.room, None)
        # MLA pools keep kv_buffer_tensors unset; kv_args.page_size is the
        # same page size used for source addressing.
        page_size = int(self.kv_args.page_size)
        start = (req.decode_prefix_len or 0) + (
            kv_chunk.index_slice.start * page_size)
        n_tokens = kv_chunk.num_kv_tokens or (
            len(kv_chunk.prefill_kv_indices) * page_size)
        source_slot = self._room_source_slots.get(kv_chunk.room)
        if source_slot is None:
            logger.error(
                "[CodecStaging] no source slot bound for room=%s", kv_chunk.room)
            return (-1, False)
        if self.codec is None:
            logger.error("[CodecStaging] codec plane not bound")
            return (-1, False)
        ok = self.codec.submit_staging(
            room=kv_chunk.room,
            req_pool_idx=source_slot,
            chunk_idx=chunk_idx,
            chunk_start=start,
            chunk_end=start + n_tokens,
            last_chunk=kv_chunk.is_last_chunk,
            dst_addr=target_info.staging_base_ptr + c_offset,
            dst_capacity=target_info.staging_total_size - c_offset,
            dst_rank=int(target_info.dst_tp_rank),
            session=req.mooncake_session_id,
            src_rank=int(self.kv_args.engine_rank),
        )
        if not ok:
            return (-1, False)
        self.send_chunk_ready(
            room=req.room,
            chunk_idx=chunk_idx,
            page_start=kv_chunk.index_slice.start,
            num_pages=len(kv_chunk.prefill_kv_indices),
            writer_id=req.mooncake_session_id,
            targets=[(req.endpoint, req.dst_port)],
        )
        return (0, False)


class CodecStagingKVSender(MooncakeKVSender):
    """Stock staging sender; only records the request's source pool row so
    the staging action can resolve codec source pages."""

    def bind_source_slot(self, req_pool_idx: int) -> None:
        self.kv_mgr._room_source_slots[self.bootstrap_room] = int(req_pool_idx)

    def send(self, kv_indices, state_indices=None, num_kv_tokens=None,
             indices_event=None):
        # State components travel as codec component frames. Passing
        # state_indices would also run the stock maybe_send_extra path on the
        # last chunk and duplicate state (possibly into no destination).
        super().send(kv_indices, None, num_kv_tokens, indices_event)

    def clear(self):
        self.kv_mgr._room_source_slots.pop(self.bootstrap_room, None)
        if self.kv_mgr.codec is not None:
            self.kv_mgr.codec.clear_request(self.bootstrap_room)
        super().clear()

    def abort(self):
        self.kv_mgr._room_source_slots.pop(self.bootstrap_room, None)
        super().abort()


class _CodecStagingStrategy:
    """check_ready without kv_buffer_tensors: MLA pools do not populate the
    stock staging tensors, but the staging grant/watermark protocol does not
    depend on them.
    """

    def __init__(self, kv_manager, staging_buffer):
        from sglang.srt.disaggregation.common.staging_buffer import (
            staging_grid_tokens,
        )
        from sglang.srt.runtime_context import get_schedule

        self.kv_manager = kv_manager
        self.staging_buffer = staging_buffer
        page_size = kv_manager.kv_args.page_size
        self.full_chunk_pages = (
            staging_grid_tokens(get_schedule().chunked_prefill_size, page_size)
            // page_size
        )

    def check_ready(
        self, req, kv_chunk_index_start: int, num_chunk_pages: int
    ) -> tuple:
        from sglang.srt.disaggregation.common.staging_buffer import (
            StagingAllocator,
        )

        chunk_idx = (
            kv_chunk_index_start // self.full_chunk_pages
            if self.full_chunk_pages > 0
            else 0
        )
        stg = req.staging
        if stg is None or chunk_idx >= len(stg.offsets):
            return (False, chunk_idx, -1, 0, -1)
        c_offset = stg.offsets[chunk_idx]
        if c_offset == StagingAllocator.ALLOC_OVERSIZED:
            return (False, chunk_idx, StagingAllocator.ALLOC_OVERSIZED, 0, -1)
        if c_offset < 0:
            return (False, chunk_idx, -1, 0, -1)
        c_round = stg.rounds[chunk_idx]
        c_end = stg.ends[chunk_idx]
        if not self.kv_manager._is_watermark_ready(
            req.mooncake_session_id, c_round, c_end
        ):
            return (False, chunk_idx, c_offset, c_round, c_end)
        return (True, chunk_idx, c_offset, c_round, c_end)


def _codec_staging_strategy(self, staging_buffer):
    if not self.enable_staging:
        return None
    return _CodecStagingStrategy(self, staging_buffer)


CodecStagingKVManager._try_create_staging_strategy = _codec_staging_strategy


class CodecStagingDataPlane:
    """Staging-control codec plane: stock allocator/CHUNK_READY/watermark,
    codec writes the frames directly into the granted decode staging range.

    The grant is one
    contiguous staging range per chunk, handed out by STAGING_RSP. Each pack
    is placed sequentially inside that range; the stock staging worker then
    sends CHUNK_READY after this class confirms every pack landed.
    """

    def __init__(self, manager, service: CodecService):
        self._mgr = manager
        self.service = service
        self._sink = None
        self._session = None
        self._chunks: dict = {}
        self._lock = threading.Lock()

    def clear_request(self, room: int) -> None:
        with self._lock:
            prefix = f"{int(room)}:"
            for key in [k for k in self._chunks if k.startswith(prefix)]:
                self._chunks.pop(key, None)
        self.service.clear_request(str(room))

    def cancel(self, req_pool_idx: int) -> dict:
        return self.service.cancel_request(req_pool_idx)

    def _ensure_sink(self, session: str, dst_rank: int) -> bool:
        with self._lock:
            if self._sink is None:
                # Default P2P handshake: the session is the decode engine's
                # dialable address (host:rpc_port), no metadata server needed.
                # Setting SGLANG_PD_CODEC_METADATA_SERVER switches back to
                # resolving a named segment through that server.
                metadata_server = (
                    os.environ.get("SGLANG_PD_CODEC_METADATA_SERVER")
                    or "P2PHANDSHAKE"
                )
                protocol = os.environ.get("MOONCAKE_PROTOCOL", "rdma")
                sink = MooncakeSink(
                    self.service.pools,
                    session_id=session,
                    dst_addrs=[0],
                    dst_lengths=[0],
                    ib_device=getattr(self._mgr.kv_args, "ib_device", "") or "",
                    hostname=get_local_ip_auto(),
                    metadata_server=metadata_server,
                    protocol=protocol,
                    sync=True,
                )
                logger.info(
                    "codec staging sink: session=%s metadata=%s protocol=%s",
                    session, metadata_server, protocol,
                )
                sink.set_settle_callback(self._on_settle)
                self.service.start(sink)
                self._sink = sink
            # Each decode rank owns its own segment; register it as its
            # TransferInfo is first seen so packs route by dst_rank.
            self._sink.register_session(dst_rank, session)
            return True

    @staticmethod
    def _grant_plan(dst_addr: int, capacity: int, packs) -> tuple:
        """Sequential (addr, len) grants for one chunk's packs."""
        addrs, lengths, off = [], [], 0
        for msg in packs:
            used = HEADER_SIZE + int(msg.payload_bytes)
            if used > capacity - off:
                return None
            addrs.append(dst_addr + off)
            lengths.append(used)
            off += used
        return addrs, lengths

    def submit_staging(
        self,
        *,
        room: int,
        req_pool_idx: int,
        chunk_idx: int,
        chunk_start: int,
        chunk_end: int,
        last_chunk: bool,
        dst_addr: int,
        dst_capacity: int,
        dst_rank: int,
        session: str,
        src_rank: int = 0,
        timeout_s: float = 1800.0,
    ) -> bool:
        if not self._ensure_sink(session, dst_rank):
            return False
        chunk_key = f"{int(room)}:{int(chunk_idx)}:{int(dst_rank)}"
        event = threading.Event()
        state = {"remaining": None, "failed": False, "reason": None,
                 "event": event}
        with self._lock:
            self._chunks[chunk_key] = state

        def on_planned(packs_by_rank):
            packs = packs_by_rank.get(int(dst_rank))
            if not packs:
                packs = [m for group in packs_by_rank.values() for m in group]
            plan = self._grant_plan(dst_addr, dst_capacity, packs)
            if plan is None:
                state["failed"] = True
                state["reason"] = "codec chunk exceeds the staging range"
                state["remaining"] = 0
                event.set()
                return False
            addrs, lengths = plan
            self._sink.attach_grant(chunk_key, addrs, lengths)
            state["remaining"] = len(addrs)
            return True

        ok = self.service.submit_chunk(
            request_id=chunk_key,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
            last_chunk=last_chunk,
            req_pool_idx=req_pool_idx,
            src_rank=src_rank,
            room=room,
            on_planned=on_planned,
            dst_rank_filter=dst_rank,
        )
        if not ok:
            with self._lock:
                self._chunks.pop(chunk_key, None)
            return False
        event.wait(timeout_s)
        with self._lock:
            failed = state["failed"] or state["remaining"] not in (0,)
            reason = state["reason"]
            self._chunks.pop(chunk_key, None)
        if failed:
            logger.warning("codec staging chunk failed room=%s chunk=%s: %s",
                           room, chunk_idx, reason)
            return False
        return True

    def _on_settle(self, request_id: str, dst_rank: int, ok: bool,
                   reason=None) -> None:
        with self._lock:
            state = self._chunks.get(request_id)
            if state is None:
                return
            if not ok:
                state["failed"] = True
                state["reason"] = reason or "mooncake transfer failed"
            if state["remaining"] is not None:
                state["remaining"] -= 1
                if state["remaining"] <= 0:
                    state["event"].set()
