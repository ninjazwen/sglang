"""Codec view of the canonical PD contract YAML.

The parser/validator lives in :mod:`sglang.srt.configs.pd_contract`; this
module only exposes the typed fields the codec session/operator layer needs,
so there is a single YAML schema implementation in the tree.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.configs.pd_contract import (
    PDComponent as ContractComponent,
)
from sglang.srt.configs.pd_contract import (
    PDContract,
    PDContractError,
    load_pd_contract as _load_pd_contract,
)


class ContractError(ValueError):
    pass


class PdContract:
    """Codec-facing view over a validated ``PDContract``."""

    def __init__(self, contract: PDContract):
        self._contract = contract
        self._fields = contract.fields

    @property
    def raw_data(self):
        return self._contract.data

    @property
    def schema_version(self):
        return self._fields.schema_version

    @property
    def role(self):
        return self._fields.role

    @property
    def model_name(self):
        return self._fields.model.name

    @property
    def dp(self):
        return self._fields.service.parallel.dp

    @property
    def tp(self):
        return self._fields.service.parallel.tp

    @property
    def ep(self):
        return self._fields.service.parallel.ep

    @property
    def cp(self):
        return self._fields.service.parallel.cp

    @property
    def page_size(self):
        return self._fields.service.page_size

    @property
    def kv_cache_dtype(self):
        return self._fields.service.kv_cache_dtype

    @property
    def transfer(self):
        return self._fields.transfer

    @property
    def block_tokens(self):
        return self.transfer.block_tokens if self.transfer else 1536

    @property
    def layers_per_group(self):
        return self.transfer.layers_per_group if self.transfer else 0

    @property
    def min_message_bytes(self):
        return self.transfer.min_message_bytes if self.transfer else 0

    @property
    def max_message_bytes(self):
        return self.transfer.max_message_bytes if self.transfer else 0

    @property
    def mix_components(self):
        return self.transfer.mix_components if self.transfer else False

    @property
    def transfer_mode(self):
        return getattr(self.transfer, "mode", "auto") if self.transfer else "auto"

    @property
    def ring_slots(self):
        return dict(self._fields.handoff.ring_slots) if self._fields.handoff else {}

    @property
    def components(self):
        return dict(self._fields.conversion.components)

    @property
    def payload_crc32c(self):
        return bool(self._fields.integrity and self._fields.integrity.payload_crc32c)

    @property
    def decode_tp(self):
        return self._fields.decode.parallel.tp if self._fields.decode else 0

    @property
    def decode_dp(self):
        return self._fields.decode.parallel.dp if self._fields.decode else 1

    @property
    def decode_ep(self):
        return self._fields.decode.parallel.ep if self._fields.decode else 1

    @property
    def decode_cp(self):
        return self._fields.decode.parallel.cp if self._fields.decode else 1

    @property
    def decode_page_size(self):
        return (self._fields.decode.page_size or 0) if self._fields.decode else 0

    @property
    def decode_kv_cache_dtype(self):
        return (self._fields.decode.kv_cache_dtype or "") if self._fields.decode else ""

    @property
    def decode_components(self):
        return dict(self._fields.decode.components) if self._fields.decode else {}

    @property
    def operator_vendor(self):
        return self._fields.conversion.vendor

    @property
    def operator_name(self):
        return self._fields.conversion.operator

    @property
    def operator_device(self):
        return getattr(self._fields.conversion, "device", "")

    @property
    def component_operators(self):
        conversion = self.components
        decode = self.decode_components
        out = {}
        for name in set(conversion) | set(decode):
            operator = (
                getattr(decode.get(name), "operator", "")
                or getattr(conversion.get(name), "operator", "")
            )
            if operator:
                out[name] = operator
        return out

    def contract_hash(self) -> str:
        return self._contract.contract_hash()

    def contract_hash_bytes(self) -> bytes:
        return bytes.fromhex(self.contract_hash())[:16]


def load_pd_contract(path: str, expected_role: Optional[str] = "prefill") -> PdContract:
    try:
        contract = _load_pd_contract(path, expected_role=expected_role)
    except PDContractError as exc:
        raise ContractError(str(exc)) from exc
    return PdContract(contract)


__all__ = ["ContractComponent", "ContractError", "PdContract", "load_pd_contract"]
