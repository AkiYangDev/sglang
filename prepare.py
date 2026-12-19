"""Generate the same CustomDataset text format and seeds as issue 25."""
import hashlib
import json
import os
import random
import re
import string
from pathlib import Path

from tokenizers import Tokenizer

model = Path(os.environ["MODEL_PATH"])
tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
words = sorted(w[1:] for w in tokenizer.get_vocab() if re.fullmatch("Ġ[a-z]{2,6}", w))
if len(words) != 13359:
    raise ValueError("Unexpected tokenizer vocabulary for issue 25")
shared = random.Random(100).choices(string.ascii_lowercase, k=922 * 128 - 2)
seen = set()
for name, count, seed in (("warm48", 48, 1301), ("c100_seed312", 400, 312), ("c100_seed313", 400, 313)):
    rng = random.Random(seed)
    pages_total = 0
    with Path(name + ".jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for i in range(count):
            pages = 921 if i % 5 in (0, 3) else 922
            pages_total += pages
            head = shared[:pages * 128 - 2]
            suffix = rng.choices(words, k=131072 - 6 - len(head))
            if pages == 921:
                while suffix[0] == shared[len(head)]:
                    suffix[0] = rng.choice(words)
            prompt = " ".join(head + suffix)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            if digest in seen:
                raise ValueError("Duplicate prompt")
            seen.add(digest)
            out.write(json.dumps(dict(question=prompt, answer="", max_tokens=1)) + "\n")
    if count == 400 and pages_total * 128 != 47185920:
        raise ValueError("Unexpected number of prefix pages")
    print(name, count, "planned cached tokens", pages_total * 128)
