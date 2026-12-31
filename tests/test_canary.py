import asyncio
import dataclasses
import unittest

from looper_cookbook.verifiers.base import Score

from step_trace import canary


@dataclasses.dataclass
class Episode:
    reward: float


class CanaryTest(unittest.TestCase):
    def test_is_read_at_least_once_and_scaled_by_the_idle_time(self):
        async def read(sandbox, cpu_s):
            return 3.0

        async def slowdowns():
            async with canary.metered(None, idle=1.5, read=read)() as found:
                pass
            return found

        self.assertEqual(set(asyncio.run(slowdowns())), {2.0})

    def test_only_answered_zeros_are_graded_again(self):
        graded_again = []

        class Passing:
            async def build(self):
                return self

            async def verify(self, messages, environment):
                graded_again.append(messages)
                return Score(reward=1.0)

        episodes = [Episode(0.0), Episode(0.0), Episode(1.0)]
        attempt_of = {id(episode): i for i, episode in enumerate(episodes)}
        graded = {
            0: (Passing(), "answered", True),
            1: (Passing(), "no code", False),
            2: (Passing(), "passed", True),
        }
        self.assertEqual(asyncio.run(canary.regrade(episodes, graded, attempt_of)), 1)
        self.assertEqual([e.reward for e in episodes], [1.0, 0.0, 1.0])
        self.assertEqual(graded_again, ["answered"])
        self.assertEqual(attempt_of[id(episodes[0])], 0)


if __name__ == "__main__":
    unittest.main()
