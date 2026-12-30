"""DeepCoder's problems, read from downloaded files, and a check that none we train on is one we measure on.

The dataset is read file by file with a resumable download: streaming it stalled, and the files are public, so no
saved login is sent.
"""
import re

from looper_cookbook.recipes.code_rl import tasks as deepcoder


def files(subset, split):
    """The subset's parquet files for a split, in order, each downloaded when it is first read."""
    from huggingface_hub import HfApi, hf_hub_download
    listed = HfApi(token=False).list_repo_tree(deepcoder.DATASET, subset, repo_type="dataset", revision=deepcoder.REVISION)
    for path in sorted(f.path for f in listed if f.path.startswith(f"{subset}/{split}-")):
        yield hf_hub_download(deepcoder.DATASET, path, repo_type="dataset", revision=deepcoder.REVISION, token=False)


def rows(subset, split):
    import pyarrow.parquet as parquet
    for path in files(subset, split):
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=16):
            yield from batch.to_pylist()


def problems(split, subsets=None, limit=None, read=rows):
    """What the cookbook's load() gives: subset after subset, the first `limit` rows of each that make a problem."""
    found = []
    for subset in subsets or deepcoder.SUBSETS[split]:
        kept = 0
        for row in read(subset, split):
            made = deepcoder.problem(row, max_tests=32, max_test_chars=65_536)
            if made is None:
                continue
            found.append(made)
            kept += 1
            if limit is not None and kept >= limit:
                break
    return found


def statement(question):
    """The words of the problem itself, without the instructions every problem is asked under."""
    body = question.removeprefix(deepcoder._EXPERT).split("### Format:", 1)[0]
    return re.findall(r"[a-z0-9]+", body.lower())


def shingles(words, size=5):
    return {tuple(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def leaks(train, held_out, similar=0.5):
    """The indices of training problems that repeat a held-out one: the same words, much the same words (Jaccard
    similarity of five-word runs of at least `similar`), or the same three or more tests."""
    seen = [(shingles(statement(h.question)), frozenset((t.input, t.output) for t in h.tests)) for h in held_out]
    found = []
    for i, problem in enumerate(train):
        mine, tests = shingles(statement(problem.question)), frozenset((t.input, t.output) for t in problem.tests)
        for theirs, their_tests in seen:
            common = len(mine & theirs)
            if common and common / len(mine | theirs) >= similar or len(tests & their_tests) >= 3 and (tests <= their_tests or their_tests <= tests):
                found.append(i)
                break
    return found
