# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from functools import lru_cache

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.model_executor.layers.activation import GeluAndMul

from .utils import convert, register_layer, get_layer, _fake_impl

logger = init_logger(__name__)


@GeluAndMul.register_oot(name="GeluAndMul")
class SpyreGELU(GeluAndMul):
    """Out-of-tree (OOT) GELU implementation for IBM's Spyre device.

    Supports both exact and tanh-approximate GELU variants.
    Used in BERT-family encoder FFN layers.
    """

    _dynamic_arg_dims = {"x": []}

    def __init__(self, approximate: str = "none", *args, **kwargs):
        super().__init__(*args, **kwargs)

        logger.debug("Building custom SpyreGELU")

        self.approximate = approximate
        self._target_device = torch.device("spyre")
        self._target_dtype = torch.float16

        if approximate == "tanh":
            self.maybe_compiled_forward_spyre = self.maybe_compile(
                self._forward_spyre_tanh
            )
        else:
            self.maybe_compiled_forward_spyre = self.maybe_compile(
                self._forward_spyre_exact
            )

        self._layer_name = register_layer(self, "spyre_gelu")

        logger.debug_once(
            "SpyreGELU: Dispatch: enabled=%s, Forward method=%s, Compiled=%s",
            self.enabled(),
            self._forward_method.__name__,
            self.maybe_compiled_forward_spyre is not self._forward_spyre_exact,
        )

    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        """OOT forward pass using custom op to bypass torch.compile."""
        output = torch.empty_like(x)
        torch.ops.vllm.spyre_gelu(x, output, self._layer_name)
        return output

    @staticmethod
    def _forward_spyre_exact(x: torch.Tensor) -> torch.Tensor:
        """Exact GELU kernel for Spyre."""
        return F.gelu(x, approximate="none")

    @staticmethod
    def _forward_spyre_tanh(x: torch.Tensor) -> torch.Tensor:
        """Tanh-approximate GELU kernel for Spyre."""
        return F.gelu(x, approximate="tanh")

    def _forward_spyre_impl(self, x: torch.Tensor) -> torch.Tensor:
        """Spyre device execution: device transfer, kernel call, transfer back."""
        x_dtype = x.dtype
        x_device = x.device

        out = self.maybe_compiled_forward_spyre(
            convert(x, self._target_device, self._target_dtype)
        )

        return convert(out, x_device, x_dtype)


def _op_func(
    x: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Custom op implementation — runs outside torch.compile graph."""
    layer = get_layer(layer_name)
    result = layer._forward_spyre_impl(x)
    output.copy_(result)


@lru_cache(maxsize=1)
def register():
    """Register the spyre_gelu custom op with vLLM."""
    direct_register_custom_op(
        op_name="spyre_gelu",
        op_func=_op_func,
        mutates_args=["output"],
        fake_impl=_fake_impl,
    )
    logger.info("Registered custom op: SpyreGELU")
(dt-inductor) [dilip@dilip-spyre-dev-pf custom_ops]$ 

