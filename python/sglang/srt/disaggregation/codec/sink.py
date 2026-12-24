"""Mooncake sink for codec pages (synchronous RDMA writes).

One sink per prefill process owns one TransferEngine and registers every
codec pool region once. Each wire message is one ``batch_transfer_sync_write``
into a granted decode page; success releases the page to the pool, failure
quarantines it. Decode staging is synchronous, so no background completion
poller is needed.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from typing import Optional, Sequence

from sglang.srt.disaggregation.codec.page_pool import CodecPagePools, PageMessage

logger = logging.getLogger(__name__)


class MooncakeSink:
    """Synchronous Mooncake sink with per-request / per-rank grant routing."""

    def __init__(
        self,
        pools: CodecPagePools,
        session_id: str,
        dst_addrs: Sequence[int],
        dst_lengths: Sequence[int],
        ib_device: str = "",
        hostname: str = "",
        poll_interval_s: float = 0.01,
        register_at_start: bool = True,
        metadata_server: str = "P2PHANDSHAKE",
        protocol: str = "rdma",
        session_ids_by_rank: Optional[dict] = None,
        session_ids_by_request: Optional[dict] = None,
        sync: bool = True,
    ):
        self._pools = pools
        self._session_id = session_id
        self._session_ids = {
            int(rank): name for rank, name in (session_ids_by_rank or {}).items()
        }
        self._session_ids_by_request = {
            str(rid): sid for rid, sid in (session_ids_by_request or {}).items()
        }
        self._dst_addrs = list(dst_addrs)
        self._dst_lengths = list(dst_lengths)
        self._ib_device = ib_device
        self._hostname = hostname
        self._metadata_server = metadata_server
        self._protocol = protocol
        self._engine = None
        self._registered_regions: list[tuple[int, int]] = []
        self._grants: dict[str, deque] = {}
        self._on_settle = None
        self._messages_sent = 0
        self._bytes_sent = 0
        self._messages_failed = 0
        if register_at_start:
            self._register_all_regions()

    def _engine_instance(self):
        if self._engine is None:
            import uuid

            from mooncake.engine import TransferEngine

            protocol = self._protocol
            if self._metadata_server == "P2PHANDSHAKE":
                hostname = self._hostname
                if not hostname:
                    from sglang.srt.utils.network import get_local_ip_auto

                    hostname = get_local_ip_auto()
                name = hostname
                protocol = (
                    os.environ.get("MC_PROTOCOL")
                    or os.environ.get("MOONCAKE_PROTOCOL")
                    or protocol
                )
                if os.environ.get("MC_FORCE_TCP") == "1":
                    protocol = "tcp"
            else:
                hostname = self._hostname or self._session_id.split(":", 1)[0]
                name = f"{hostname}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
            self._engine = TransferEngine()
            ret = self._engine.initialize(
                name, self._metadata_server, protocol, self._ib_device
            )
            if ret != 0:
                raise RuntimeError(
                    f"Mooncake TransferEngine initialize failed: {ret}"
                )
        return self._engine

    def _register_all_regions(self) -> None:
        engine = self._engine_instance()
        for comp in self._pools.components():
            base, length = self._pools.registration_region(comp)
            ret = engine.register_memory(base, length)
            if ret != 0:
                raise RuntimeError(
                    f"Mooncake register_memory failed for {comp!r}: {ret}"
                )
            self._registered_regions.append((base, length))

    def attach_grant(
        self, request_id: str, dst_addrs: Sequence[int], dst_lengths: Sequence[int]
    ) -> None:
        if len(dst_addrs) != len(dst_lengths):
            raise ValueError("grant addrs/lengths mismatch")
        self._grants[request_id] = deque(zip(dst_addrs, dst_lengths))

    def detach_grant(self, request_id: str) -> None:
        self._grants.pop(request_id, None)

    def register_session(self, dst_rank: int, session_id: str) -> None:
        self._session_ids[int(dst_rank)] = session_id

    def register_request_session(self, request_id: str, session_id: str) -> None:
        self._session_ids_by_request[str(request_id)] = session_id

    def set_settle_callback(self, callback) -> None:
        self._on_settle = callback

    def _settle(self, message: PageMessage, ok: bool, reason=None) -> None:
        if self._on_settle is not None:
            try:
                self._on_settle(
                    message.request_id, int(message.dst_rank), ok, reason
                )
            except Exception:  # noqa: BLE001
                logger.exception("codec sink settle callback failed")

    def _route(self, message: PageMessage):
        pages = self._grants.get(message.request_id)
        if pages is not None:
            if not pages:
                raise RuntimeError(
                    f"codec sink: receiver grant exhausted for "
                    f"{message.request_id!r}"
                )
            return pages.popleft()
        return self._dst_addrs, self._dst_lengths

    def _session_for(self, message: PageMessage) -> str:
        rid = getattr(message, "request_id", None)
        if rid is not None and str(rid) in self._session_ids_by_request:
            return self._session_ids_by_request[str(rid)]
        return self._session_ids.get(int(message.dst_rank), self._session_id)

    def __call__(self, message: PageMessage) -> None:
        try:
            dst_addrs, dst_lengths = self._route(message)
            descs = message.send_descriptor(dst_addrs, dst_lengths)
            srcs = [s for s, _, _ in descs]
            dsts = [d for _, d, _ in descs]
            lens = [n for _, _, n in descs]
            ret = self._engine_instance().batch_transfer_sync_write(
                self._session_for(message), srcs, dsts, lens
            )
            if ret != 0:
                raise RuntimeError(f"batch_transfer_sync_write failed: {ret}")
        except Exception as exc:  # noqa: BLE001
            self._messages_failed += 1
            self._pools.discard(message)
            self._settle(message, ok=False, reason=str(exc))
            raise
        self._messages_sent += 1
        self._bytes_sent += sum(lens)
        self._pools.release(message)
        self._settle(message, ok=True)

    def stats(self) -> dict:
        return {
            "messages_sent": self._messages_sent,
            "bytes_sent": self._bytes_sent,
            "messages_failed": self._messages_failed,
            "inflight": 0,
            "route_fallbacks": 0,
        }

    def close(self, timeout_s: float = 30.0) -> dict:
        report = {"inflight_left": 0, "unregistered": 0, "kept_registered": 0}
        if self._engine is not None:
            for base, _length in self._registered_regions:
                try:
                    ret = self._engine.batch_unregister_memory([base])
                    if ret != 0:
                        raise RuntimeError(f"ret={ret}")
                    report["unregistered"] += 1
                except Exception as exc:  # noqa: BLE001
                    logger.error("unregister %x failed: %s", base, exc)
                    report["kept_registered"] += 1
            if report["kept_registered"] == 0:
                self._registered_regions = []
        return report
