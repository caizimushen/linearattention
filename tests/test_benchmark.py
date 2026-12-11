import unittest

import torch

from benchmark import BenchmarkConfig, cached_softmax_step, run_benchmark


class BenchmarkTests(unittest.TestCase):
    def test_softmax_step_writes_the_current_token_into_the_cache(self) -> None:
        query = torch.zeros(1, 1, 1, 1)
        keys = torch.tensor([0.0, 20.0, -99.0]).reshape(1, 1, 3, 1)
        values = torch.tensor([2.0, 4.0, -400.0]).reshape_as(keys)
        current_key = torch.tensor([[[3.0]]])
        current_value = torch.tensor([[[9.0]]])
        output = cached_softmax_step(query, current_key, current_value, keys, values)
        torch.testing.assert_close(output, torch.full_like(query, 5.0))
        torch.testing.assert_close(keys[:, :, -1], current_key)
        torch.testing.assert_close(values[:, :, -1], current_value)

    def test_decode_reports_actual_cache_scaling(self) -> None:
        torch.set_num_threads(2)
        config = BenchmarkConfig(
            prefill_lengths=(5, 9), decode_lengths=(3, 9), heads=2, head_width=8,
            chunk_size=4, warmup=1, rounds=2, prefill_calls=1, decode_calls=2,
        )
        report = run_benchmark(config, torch.device("cpu"))
        storage = {(row["method"], row["tokens"]): row["state_bytes"] for row in report["decode"]}
        self.assertEqual(storage, {("softmax", 3): 384, ("softmax", 9): 1152, ("linear", 3): 576, ("linear", 9): 576})
        self.assertEqual(len(report["prefill"]), 6)
        self.assertLess(report["equivalence"]["parallel_max_abs_error"], 1e-5)
        self.assertLess(report["equivalence"]["recurrent_max_abs_error"], 1e-5)
