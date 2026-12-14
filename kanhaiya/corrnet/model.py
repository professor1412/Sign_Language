"""Checkpoint-compatible CorrNet with the original shared classification head."""
import torch
from torch.nn import functional as F

from .slr_network import SLRModel


class CorrNet(SLRModel):
    def __init__(self, classes):
        super().__init__(classes, "resnet18", 2, use_bn=True,
                         loss_weights={"SeqCTC": 1., "ConvCTC": 1., "Dist": 25.})

    def forward(self, video, lengths=None):
        if video.ndim == 4:
            lengths = torch.tensor([len(video)])
            video = video.unsqueeze(0)
        return super().forward(video, lengths)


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


def teacher_loss(student, teacher, temperature=4):
    """Optional extra teacher loss on valid positions only."""
    seq = student["sequence_logits"].float()
    ref = teacher["sequence_logits"].float()
    if seq.shape != ref.shape or not torch.equal(student["feat_len"], teacher["feat_len"]):
        raise ValueError("Teacher/student timings or classes differ")
    valid = torch.arange(len(seq))[:, None] < student["feat_len"][None, :]
    valid = valid.to(seq.device)
    return F.kl_div((seq[valid] / temperature).log_softmax(-1),
                    (ref[valid].detach() / temperature).softmax(-1),
                    reduction="batchmean") * temperature**2
