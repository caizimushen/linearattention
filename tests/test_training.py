import math
import tempfile
import unittest
from pathlib import Path

import torch

from corpus import load_corpus, split_corpus
from model import CharacterTransformer, ModelConfig
from train import TrainingConfig, train_one


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)

    def test_vocabulary_comes_only_from_the_training_split(self) -> None:
        corpus = split_corpus("a" * 90 + "BBBBB" + "aaaaC")
        self.assertEqual(corpus.vocab_size, 2)
        self.assertEqual(corpus.train.tolist(), [0] * 90)
        self.assertEqual(corpus.validation.tolist(), [1] * 5)
        self.assertEqual(corpus.test.tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(corpus.unknown_counts, {"validation": 5, "test": 1})

    def test_corrupted_local_dataset_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad_file = Path(directory) / "data.txt"
            bad_file.write_text("bad checksum", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_corpus(bad_file)

    def test_comparison_models_start_from_identical_parameters(self) -> None:
        config = ModelConfig(vocab_size=7, context=8, width=16, heads=2, layers=1)
        torch.manual_seed(101)
        softmax = CharacterTransformer(config, "softmax")
        torch.manual_seed(101)
        linear = CharacterTransformer(config, "linear")
        self.assertEqual(softmax.state_dict().keys(), linear.state_dict().keys())
        for name, tensor in softmax.state_dict().items():
            torch.testing.assert_close(tensor, linear.state_dict()[name], atol=0, rtol=0)

    def test_model_logits_are_causal_for_both_operators(self) -> None:
        config = ModelConfig(vocab_size=7, context=8, width=16, heads=2, layers=1, chunk_size=3)
        token_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 0]])
        changed = torch.tensor([[0, 1, 2, 3, 1, 2, 3, 4]])
        for method in ("softmax", "linear"):
            with self.subTest(method=method):
                model = CharacterTransformer(config, method).eval()
                torch.testing.assert_close(model(token_ids)[:, :4], model(changed)[:, :4])

    def test_training_evaluates_fixed_validation_and_test_targets(self) -> None:
        corpus = split_corpus("ab cd\n" * 100)
        model = ModelConfig(vocab_size=corpus.vocab_size, context=8, width=16, heads=2, layers=1)
        config = TrainingConfig(steps=3, batch_size=2, eval_every=2, learning_rate=0.001)
        for method in ("softmax", "linear"):
            with self.subTest(method=method):
                run = train_one(corpus, model, config, method, 17, torch.device("cpu"))
                self.assertEqual([row["step"] for row in run["history"]], [0, 2, 3])
                self.assertEqual(run["history"][-1]["targets"], 24)
                self.assertEqual(run["test"]["targets"], 24)
                self.assertEqual(run["training_tokens"], 48)
                self.assertTrue(math.isfinite(run["test"]["bits_per_character"]))
