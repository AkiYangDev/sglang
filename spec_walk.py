"""A symbolic, greedy one-chain example. No weights, network or accelerator required."""

from itertools import product


def verify(anchor, drafts, predictions, prefix_len):
    """predictions[i] follows the i-th input, starting with the known anchor."""
    inputs = (anchor, *drafts)
    assert len(inputs) == len(predictions)
    correct = 0
    for candidate, prediction in zip(drafts, predictions):
        if candidate != prediction:
            break
        correct += 1
    outputs = (*drafts[:correct], predictions[correct])
    consumed = inputs[: correct + 1]
    return consumed, outputs, prefix_len + len(consumed)


def cases():
    # Values are symbols, not tokenizer IDs. The three examples are independent.
    yield "partial", 0, (1, 2, 3, 4), (1, 5, 3, 4, 6)
    yield "all", 5, (7, 3, 4, 6), (7, 3, 4, 6, 8)
    yield "none", 0, (5, 3, 4, 6), (1, 3, 4, 6, 8)


def patterns():
    for width in range(1, 9):
        for matches in product((False, True), repeat=width):
            drafts = tuple(range(1, width + 1))
            predictions = tuple(i if hit else 100 + i for i, hit in zip(drafts, matches))
            yield (0, *drafts), (*predictions, 200), matches


def main():
    total = 0
    for name, anchor, drafts, predictions in cases():
        consumed, output, length = verify(anchor, drafts, predictions, 222)
        print(name, "KV inputs", consumed, "new output", output, "length", length)
        total += len(output)
    assert total == 8
    print(f"AL={total / 3:.2f} accepted_drafts={total - 3}/12")

    # Start the next round with the correction, before its KV has been computed.
    _, anchor, drafts, predictions = next(cases())
    _, first, prefix = verify(anchor, drafts, predictions, 222)
    consumed, output, length = verify(first[-1], (3, 4, 6, 8), (7, 4, 6, 8, 0), prefix)
    assert (consumed, output, length) == ((5,), (7,), 225)
    print("round 2 KV inputs", consumed, "new output", output, "length", length)

    count = 0
    for inputs, predictions, matches in patterns():
        consumed, output, length = verify(inputs[0], inputs[1:], predictions, 222)
        k = matches.index(False) if False in matches else len(matches)
        assert consumed == inputs[: k + 1]
        assert output == predictions[: k + 1]
        assert length == 222 + k + 1
        count += 1
    assert count == 510
    print("PASS", count, "match patterns")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    main()
