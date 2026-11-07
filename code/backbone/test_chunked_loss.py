"""Regression: chunking must preserve response-only CE and both gradients."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from model import chunked_response_loss


class ChunkedLossTest(unittest.TestCase):
    def test_value_and_gradients_match_dense_loss(self):
        torch.manual_seed(7)
        for chunk_size in (1, 4, 128):
            with self.subTest(chunk_size=chunk_size):
                model = SimpleNamespace(lm_head=torch.nn.Linear(8, 17, bias=False),
                                        config=SimpleNamespace(loss_chunk_size=chunk_size), training=True)
                hidden = torch.randn(2, 7, 8, requires_grad=True)
                labels = torch.randint(0, 17, (2, 7))
                labels[:, :2] = -100
                labels[1, -2:] = -100
                actual = chunked_response_loss(model, hidden, labels)
                actual_grads = torch.autograd.grad(actual, (hidden, model.lm_head.weight), retain_graph=True)
                expected = F.cross_entropy(model.lm_head(hidden[:, :-1]).reshape(-1, 17),
                                           labels[:, 1:].reshape(-1))
                expected_grads = torch.autograd.grad(expected, (hidden, model.lm_head.weight))
                torch.testing.assert_close(actual, expected)
                for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(actual_grad, expected_grad)


if __name__ == "__main__":
    unittest.main()
