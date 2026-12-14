"""Checkpoint-compatible CorrNet with the original shared classification head."""
import torch
from torch import nn
from torch.nn import functional as F

from .BiLSTM import BiLSTMLayer
from .normalized_linear import NormLinear
from .resnet import BasicBlock, ResNet
from .tconv import TemporalConv


class CorrNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv2d = ResNet(BasicBlock, [2, 2, 2, 2])
        self.conv2d.fc = nn.Identity()
        self.classifier = NormLinear(1024, classes)
        self.conv1d = TemporalConv(self.classifier)
        self.temporal_model = BiLSTMLayer(input_size=1024, hidden_size=1024,
                                         num_layers=2, bidirectional=True)

    def forward(self, video):
        # One complete video [T,C,H,W]. No batch padding enters either loss.
        frames = self.conv2d(video.transpose(0, 1).unsqueeze(0))
        features, auxiliary, lengths = self.conv1d(
            frames.T.unsqueeze(0), torch.tensor([len(video)]))
        if lengths.item() != len(features):
            raise ValueError("Temporal output length mismatch")
        encoded = self.temporal_model(features, lengths)["predictions"]
        return self.classifier(encoded).float(), auxiliary.float()

    def train(self, mode=True):
        super().train(mode)
        if mode:
            # One video per update. Keep running stats fixed during recomputation.
            for module in self.modules():
                if isinstance(module, (nn.BatchNorm3d, nn.BatchNorm1d)):
                    module.eval()
        return self


def load_released(path, classes):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = payload.get("model_state_dict", payload.get("state_dict", payload))
    weights = {".".join(p for p in k.split(".") if p != "module"): v
               for k, v in weights.items()}
    if not torch.equal(weights["classifier.weight"], weights["conv1d.fc.weight"]):
        raise ValueError("Expected the released shared classifier")
    model = CorrNet(classes)
    model.load_state_dict(weights, strict=True)
    return model.eval()


def distill(scores, reference, temperature):
    if scores.shape != reference.shape:
        raise ValueError("Teacher/student timings or classes differ")
    return F.kl_div((scores / temperature).log_softmax(-1),
                    (reference.detach() / temperature).softmax(-1),
                    reduction="batchmean") * temperature**2


def losses(outputs, teacher, target, kd_weight):
    seq, conv = outputs
    lengths = torch.tensor([len(seq)])
    target_lengths = torch.tensor([len(target)])

    def ctc(scores):
        return F.ctc_loss(scores.log_softmax(-1), target, lengths, target_lengths,
                          blank=0, reduction="sum")

    parts = {"seq_ctc": ctc(seq), "conv_ctc": ctc(conv),
             "internal_kd": distill(conv[..., 1:], seq[..., 1:], 8),
             "teacher_kd": distill(seq, teacher, 4)}
    total = (parts["seq_ctc"] + parts["conv_ctc"] + 25 * parts["internal_kd"]
             + kd_weight * parts["teacher_kd"])
    return total, parts
