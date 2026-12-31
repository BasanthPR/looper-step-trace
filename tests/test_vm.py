import asyncio
import types
import unittest

from step_trace.vm import watch

VMSTAT = (
    "echo 'r b swpd free buff cache id'; echo '1 0 0 1 1 1 99'; "
    "echo '1 0 2048 2048 1024 1024 40'; sleep 60 & wait"
)


class WatchTest(unittest.TestCase):
    def test_stops_when_a_child_holds_the_pipe(self):
        async def readings():
            recorder = types.SimpleNamespace(vm=[], now=lambda: 1.0)
            async with watch(recorder, ("sh", "-c", VMSTAT)):
                await asyncio.sleep(0.3)
            return recorder.vm

        found = asyncio.run(asyncio.wait_for(readings(), 10))
        self.assertEqual(found, [dict(at=1.0, cpu=60, free_mb=4, swapped_mb=2)])


if __name__ == "__main__":
    unittest.main()
