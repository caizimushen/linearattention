import unittest

import torch

from linear_attention import (
    causal_linear_attention,
    causal_reference_attention,
    linear_attention_step,
    state_from_prefix,
)


class CausalAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = torch.Generator().manual_seed(81)
        self.q = torch.randn(2, 3, 11, 4, generator=rng, dtype=torch.float64)
        self.k = torch.randn(2, 3, 11, 4, generator=rng, dtype=torch.float64)
        self.v = torch.randn(2, 3, 11, 6, generator=rng, dtype=torch.float64)

    def test_weighted_average_matches_hand_calculation(self) -> None:
        # phi(0) = 1 and phi(log(0.5)) = 0.5, so the second row weights are 1 and 0.5.
        q = torch.zeros(1, 1, 2, 1, dtype=torch.float64)
        k = torch.tensor([0.0, -0.6931471805599453], dtype=q.dtype).reshape_as(q)
        v = torch.tensor([3.0, 9.0], dtype=q.dtype).reshape_as(q)
        expected = torch.tensor([3.0, 5.0], dtype=q.dtype).reshape_as(q)
        torch.testing.assert_close(causal_reference_attention(q, k, v), expected, atol=4e-6, rtol=0)
        torch.testing.assert_close(causal_linear_attention(q, k, v, chunk_size=1), expected, atol=4e-6, rtol=0)

    def test_parallel_matches_explicit_kernel_at_chunk_boundaries(self) -> None:
        expected = causal_reference_attention(self.q, self.k, self.v)
        for size in (1, 4, 11, 16):
            with self.subTest(chunk_size=size):
                actual = causal_linear_attention(self.q, self.k, self.v, chunk_size=size)
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_parallel_gradients_match_explicit_kernel(self) -> None:
        inputs = tuple(x.requires_grad_() for x in (self.q, self.k, self.v))
        reference = causal_reference_attention(*inputs)
        parallel = causal_linear_attention(*inputs, chunk_size=4)
        upstream = torch.linspace(-1, 1, reference.numel(), dtype=reference.dtype).reshape_as(reference)
        for actual, expected in zip(
            torch.autograd.grad(parallel, inputs, upstream),
            torch.autograd.grad(reference, inputs, upstream),
        ):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_changing_future_keys_and_values_leaves_prefix_unchanged(self) -> None:
        changed_keys, changed_values = self.k.clone(), self.v.clone()
        changed_keys[:, :, 6:] += 50
        changed_values[:, :, 6:] -= 75
        actual = causal_linear_attention(self.q, changed_keys, changed_values, chunk_size=4)
        expected = causal_linear_attention(self.q, self.k, self.v, chunk_size=4)
        torch.testing.assert_close(actual[:, :, :6], expected[:, :, :6])

    def test_recurrent_outputs_match_full_sequence_with_fixed_state_size(self) -> None:
        outputs = []
        state = None
        for q, k, v in zip(self.q.unbind(2), self.k.unbind(2), self.v.unbind(2)):
            output, state = linear_attention_step(q, k, v, state)
            self.assertEqual(state.kv.shape, (2, 3, 4, 6))
            self.assertEqual(state.key_sum.shape, (2, 3, 4))
            outputs.append(output)
        expected = causal_reference_attention(self.q, self.k, self.v)
        torch.testing.assert_close(torch.stack(outputs, dim=2), expected, atol=1e-12, rtol=1e-12)

    def test_prefill_state_can_continue_the_same_sequence(self) -> None:
        state = state_from_prefix(self.k[:, :, :7], self.v[:, :, :7])
        output, _ = linear_attention_step(self.q[:, :, 7], self.k[:, :, 7], self.v[:, :, 7], state)
        expected = causal_reference_attention(self.q, self.k, self.v)[:, :, 7]
        torch.testing.assert_close(output, expected, atol=1e-12, rtol=1e-12)

    def test_half_precision_accumulates_state_in_float32(self) -> None:
        q, k, v = (value.to(torch.float16) for value in (self.q, self.k, self.v))
        state = state_from_prefix(k[:, :, :-1], v[:, :, :-1])
        output, state = linear_attention_step(q[:, :, -1], k[:, :, -1], v[:, :, -1], state)
        expected = causal_linear_attention(q, k, v, chunk_size=4)[:, :, -1]
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(state.kv.dtype, torch.float32)
        self.assertEqual(state.key_sum.dtype, torch.float32)
        torch.testing.assert_close(output, expected)
