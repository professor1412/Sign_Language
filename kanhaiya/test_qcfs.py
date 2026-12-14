"""Fast CPU checks. Run with python kanhaiya/test_qcfs.py."""
import unittest

import torch
from torch import nn

from corrnet.data import ctc_steps
from corrnet.model import CorrNet, losses
from corrnet.qcfs import QCFS, replace, clip_values
from corrnet.resnet import Get_Correlation
from corrnet.score import distance, greedy
from corrnet.tconv import TemporalConv


class QCFSChecks(unittest.TestCase):
    def test_quantization_and_backward(self):
        q = QCFS(4, 1)
        x = torch.tensor([-1., .1, .125, .48, .72, .93, 3.], requires_grad=True)
        y = q(x)
        torch.testing.assert_close(y, torch.tensor([0., 0., .25, .5, .75, 1., 1.]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([0., 1., 1., 1., 1., 0., 0.]))
        self.assertTrue(torch.isfinite(q.log_clip.grad))
        self.assertGreater(q.log_clip.grad.abs().item(), 0)

    def test_activation_sites_and_chunk_boundaries(self):
        model = CorrNet(6).eval()
        corr = Get_Correlation(16).eval()
        x = torch.randn(1, 16, 35, 4, 4)
        with torch.no_grad():
            torch.testing.assert_close(model.conv2d.chunks(corr, x, halo=4), corr(x))
        replace(model, "backbone", 4)
        before = clip_values(model)
        self.assertEqual(len(before), 17)
        replace(model, "temporal", 4)
        after = clip_values(model)
        self.assertEqual(len(after), 19)
        self.assertTrue(before.items() <= after.items())
        self.assertFalse(any(isinstance(m, nn.ReLU) for m in model.modules()))
        self.assertIs(model.classifier, model.conv1d.fc)
        model.train()
        self.assertFalse(model.conv2d.bn1.training)

    def test_lengths_and_ctc(self):
        self.assertEqual(ctc_steps([1, 1, 2, 2]), 6)
        for frames in [1, 16, 17, 42, 475]:
            steps = (frames + 3) // 4
            self.assertEqual(TemporalConv.update_lgt(steps * 4 + 12), steps)
        seq, conv, teacher = [torch.randn(5, 1, 6, requires_grad=True) for _ in range(3)]
        loss, _ = losses((seq, conv), teacher, torch.tensor([1, 1, 3]), 1)
        loss.backward()
        self.assertTrue(torch.isfinite(seq.grad).all() and torch.isfinite(conv.grad).all())
        self.assertIsNone(teacher.grad)

    def test_greedy_and_distance(self):
        path = torch.tensor([2, 2, 0, 2, 3, 0])
        self.assertEqual(greedy(torch.eye(4)[path, None]), [2, 2, 3])
        self.assertEqual(distance([2, 3], [2, 2, 3]), 1)
        self.assertEqual(distance([1, 3], []), 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
