"""Fast CPU checks. Run with python kanhaiya/test_qcfs.py."""
import unittest

import torch
from torch import nn

from corrnet.data import ctc_steps
from corrnet.model import CorrNet, teacher_loss
from corrnet.qcfs import QCFS, convert, clip_values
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
        original = set(model.state_dict())
        convert(model, 4)
        after = clip_values(model)
        self.assertEqual(len(after), 19)
        self.assertEqual(sum(k.startswith("conv2d.") for k in after), 17)
        self.assertEqual(sum(k.startswith("conv1d.") for k in after), 2)
        self.assertEqual(set(model.state_dict()) - original, {k + ".log_clip" for k in after})
        self.assertFalse(any(isinstance(m, nn.ReLU) for m in model.modules()))
        self.assertIs(model.classifier, model.conv1d.fc)
        model.train()
        self.assertTrue(model.conv2d.bn1.training)
        self.assertEqual(model.loss_weights, {"SeqCTC": 1., "ConvCTC": 1., "Dist": 25.})
        x = torch.randn(1, 3, 4, 32, 32)
        model.conv2d.train_spatial(model.conv2d.stem, x).mean().backward()
        self.assertEqual(model.conv2d.bn1.num_batches_tracked.item(), 1)

    def test_lengths_and_ctc(self):
        self.assertEqual(ctc_steps([1, 1, 2, 2]), 6)
        temporal = TemporalConv(512, 1024, conv_type=2)
        for frames in [1, 16, 17, 42, 475]:
            steps = (frames + 3) // 4
            self.assertEqual(temporal.update_lgt(torch.tensor([steps * 4 + 12])).item(), steps)
        seq, conv, teacher = [torch.randn(5, 1, 6, requires_grad=True) for _ in range(3)]
        out = dict(sequence_logits=seq, conv_logits=conv, feat_len=torch.tensor([5]))
        model = CorrNet(6)
        loss = model.criterion_calculation(out, torch.tensor([1, 1, 3]), torch.tensor([3]))
        loss = loss + teacher_loss(out, dict(out, sequence_logits=teacher))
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
