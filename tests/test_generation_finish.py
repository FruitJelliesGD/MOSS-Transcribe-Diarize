from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from moss_transcribe_diarize.inference_utils import _generation_finish_reason


class GenerationFinishReasonTest(unittest.TestCase):
    def test_eos_at_the_budget_is_a_natural_stop(self):
        config = SimpleNamespace(eos_token_id=[2, 3])
        self.assertEqual(_generation_finish_reason(torch.tensor([9, 3]), config, 2), "stop")
        self.assertEqual(_generation_finish_reason(torch.tensor([9, 8]), config, 2), "length")
        self.assertEqual(_generation_finish_reason(torch.tensor([9, 8]), config, 3), "stop")
        self.assertEqual(_generation_finish_reason(torch.tensor([9, 8]), config, None), "stop")

    def test_single_eos_configuration(self):
        config = SimpleNamespace(eos_token_id=2)
        self.assertEqual(_generation_finish_reason([1, 2], config, 2), "stop")
        self.assertEqual(_generation_finish_reason([1, 4], config, 2), "length")


if __name__ == "__main__":
    unittest.main()
