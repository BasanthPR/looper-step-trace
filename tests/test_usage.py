"""Reading the bill must leave connections free for the session's heartbeats."""

import asyncio
import types
import unittest

from step_trace import record


class UsageTest(unittest.TestCase):
    def test_usage_is_read_a_few_requests_at_a_time(self):
        open_now, most = 0, 0

        class Operation:
            async def usage(self):
                nonlocal open_now, most
                open_now += 1
                most = max(most, open_now)
                await asyncio.sleep(0)
                open_now -= 1
                return types.SimpleNamespace(
                    num_prompt_tokens=3, num_generated_tokens=2, num_cached_tokens=1
                )

        recorder = record.Recorder()
        recorder.operations = [Operation() for _ in range(2000)]
        asyncio.run(recorder.usage())
        self.assertEqual(most, record.USAGE_CALLS)
        self.assertEqual((recorder.tokens["requests"], recorder.tokens["unread"]), (2000, 0))


if __name__ == "__main__":
    unittest.main()
