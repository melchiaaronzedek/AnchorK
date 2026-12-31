"""A tie for second place, using AnchorK's canonical reference search."""
from fractions import Fraction
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anchork"))
from twinflat import canonical

base = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
query = torch.tensor([[1., 1.]])
for metric, expected in [("ip", [2., 1.]), ("l2", [0., 1.])]:
    q = query[0].numpy()
    values = []
    for x in base.numpy():
        if metric == "ip":
            exact = Fraction(canonical.exact_ip_int(q, x), 1 << canonical.SHIFT)
        else:
            exact = canonical.exact_l2_frac(q, x)
        values.append(canonical.rn32(exact))
    scores, ids, _ = canonical.assemble(
        torch.zeros(3, dtype=torch.long), torch.arange(3), torch.tensor(values),
        1, 2, metric
    )
    print(metric, ids[0].tolist(), scores[0].tolist())
    if ids.tolist() != [[2, 0]] or scores.tolist() != [expected]:
        raise RuntimeError(f"Unexpected {metric} result")
