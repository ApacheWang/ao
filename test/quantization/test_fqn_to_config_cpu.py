# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import torch

from torchao.quantization import (
    FqnToConfig,
    Int8Tensor,
    Int8WeightOnlyConfig,
    quantize_,
)


def test_first_parameter_regex_can_skip_quantization():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 2, bias=False, device="cpu"),
        torch.nn.Linear(4, 2, bias=False, device="cpu"),
    )
    skipped_weight = model[0].weight
    config = FqnToConfig(
        {
            r"re:0\..*": None,
            r"re:.*\.weight": Int8WeightOnlyConfig(set_inductor_config=False),
        }
    )

    quantize_(model, config, filter_fn=None)

    assert model[0].weight is skipped_weight
    assert isinstance(model[1].weight, Int8Tensor)
