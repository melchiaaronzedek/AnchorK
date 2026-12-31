"""Run the public CPU example without CUDA or dataset downloads."""
from anchork import Index

for metric, expected in [("ip", [2., 1.]), ("l2", [0., 1.])]:
    index = Index(2, metric=metric)
    index.add([[1, 0], [0, 1], [1, 1]])
    scores, ids = index.search([[1, 1]], 2)
    print(metric, ids[0].tolist(), scores[0].tolist())
    if ids.tolist() != [[2, 0]] or scores.tolist() != [expected]:
        raise RuntimeError(f"Unexpected {metric} result")
