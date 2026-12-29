"""Online softmax for one row. Standard library only."""

from math import exp, isclose, log


def summary(scores, values):
    m = max(scores)
    mass = [exp(score - m) for score in scores]
    return m, sum(mass), sum(w * x for w, x in zip(mass, values, strict=True))


def merge(left, right):
    ma, la, ua = left
    mb, lb, ub = right
    m = max(ma, mb)
    a, b = exp(ma - m), exp(mb - m)
    return m, a * la + b * lb, a * ua + b * ub


def example(offset):
    scores = [offset + log(x) for x in (1, 1, 2, 4)]
    values = [2, 4, 6, 12]
    left = summary(scores[:2], values[:2])
    right = summary(scores[2:], values[2:])
    m, mass, num = merge(left, right)
    _, full_mass, full_num = summary(scores, values)
    assert isclose(num / mass, full_num / full_mass)
    assert isclose(num / mass, 8.25)
    print("logit shift", offset)
    for label, item in (("left", left), ("right", right), ("merged", (m, mass, num))):
        top, total, u = item
        print(
            f"{label:6s} max={top:.6f} sum={total:.6f} numerator={u:.6f} answer={u / total:.6f}"
        )
    _, l1, u1 = left
    _, l2, u2 = right
    print("mean of answers", round((u1 / l1 + u2 / l2) / 2, 7))
    print("no rescaling", round((u1 + u2) / (l1 + l2), 7))


if __name__ == "__main__":
    example(0)
    example(1000)
