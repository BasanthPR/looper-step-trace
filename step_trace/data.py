"""DeepCoder's problems, and a check that no training problem is also a held-out one.

The files are downloaded one by one because streaming them stalled. They are public, so no saved
Hugging Face login is sent.
"""

import re

from looper_cookbook.recipes.code_rl import tasks as deepcoder


def files(subset, split):
    """The subset's parquet files for a split, in order, each downloaded when it is first read."""
    from huggingface_hub import HfApi, hf_hub_download

    source = dict(repo_type="dataset", revision=deepcoder.REVISION)
    listed = HfApi(token=False).list_repo_tree(deepcoder.DATASET, subset, **source)
    for path in sorted(f.path for f in listed if f.path.startswith(f"{subset}/{split}-")):
        yield hf_hub_download(deepcoder.DATASET, path, token=False, **source)


def rows(subset, split):
    import pyarrow.parquet as parquet

    for path in files(subset, split):
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=16):
            yield from batch.to_pylist()


def problems(split, subsets=None, limit=None, read=rows):
    """The first `limit` usable problems of each subset, as the cookbook's load() gives them."""
    found = []
    for subset in subsets or deepcoder.SUBSETS[split]:
        kept = 0
        for row in read(subset, split):
            problem = deepcoder.problem(row, max_tests=32, max_test_chars=65_536)
            if problem is None:
                continue
            found.append(problem)
            kept += 1
            if limit is not None and kept >= limit:
                break
    return found


def statement(question):
    """The words of the problem itself, without the instructions every problem is asked under."""
    body = question.removeprefix(deepcoder._EXPERT).split("### Format:", 1)[0]
    return re.findall(r"[a-z0-9]+", body.lower())


def shingles(words, size=5):
    return {tuple(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def fingerprint(problem):
    """What leaks() compares: the five-word runs of the statement, and the tests."""
    tests = frozenset((test.input, test.output) for test in problem.tests)
    return shingles(statement(problem.question)), tests


def repeats(one, other, similar):
    words, tests = one
    other_words, other_tests = other
    same_words = len(words & other_words) / len(words | other_words) >= similar
    one_holds_the_other = tests <= other_tests or other_tests <= tests
    same_tests = len(tests & other_tests) >= 3 and one_holds_the_other
    return same_words or same_tests


def leaks(train, held_out, similar=0.5):
    """The indices of training problems that repeat a held-out one.

    A repeat has much the same words (Jaccard similarity of five-word runs of at least `similar`)
    or the same three or more tests.
    """
    held = [fingerprint(problem) for problem in held_out]
    found = []
    for i, problem in enumerate(train):
        mine = fingerprint(problem)
        if any(repeats(mine, other, similar) for other in held):
            found.append(i)
    return found
