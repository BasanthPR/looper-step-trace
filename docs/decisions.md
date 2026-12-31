# Design decisions

Four choices that shaped the project, what else I considered, and what each one costs.

## 1. Trace from the client, one row per attempt

**Accepted, 29 December 2026.**

**Context.** I wanted to know what a step waits for. The SDK version used here returns finished answers and token counts, with no server
timings, and the stock loop the recipe uses reports no step times.

**Considered**

| Option | For | Against |
|---|---|---|
| Use the async loop's metrics, `time/wait_s` and `time/train_s` | Nothing to build | They say how long a step waited, not which attempt it waited for or why |
| Wrap the client, sandbox and grader, and record each attempt | Shows the last attempt and what it was doing | Can't separate queueing from decoding on the server |
| Fork the recipe and time it from inside | Full control | I would then be measuring my fork |

**Decision.** Wrap what the recipe is given and leave its code alone ([`record.py`](../step_trace/record.py)).

**Cost.** I can say how long the client waited, never why the server took that long. Every claim in the write-ups has to stop there.

## 2. Change only the policy lag in the speed test

**Accepted, 30 December 2026.**

**Context.** The question was whether overlapping sampling with training is faster. The cookbook has two loops: `train_rl` takes turns, and
`train_rl_async` can overlap.

**Considered**

| Option | For | Against |
|---|---|---|
| Stock `train_rl` against `train_rl_async` | Compares what a user would run | Two loops differ in more than overlap, so a gain has no single cause |
| `train_rl_async` with a policy lag of 0 and 1 | One setting changes | The stock loop itself goes untimed |

**Decision.** The second, in the order 0, 1, 1, 0 so that a slow drift in the service wouldn't favour one side.

**Cost.** The 1.78 is against a lag of 0 in the same loop. It isn't a measured gain over `train_rl`, and the write-ups say so.

## 3. A larger connection pool, for sampling and heartbeats separately

**Accepted, 29 December 2026.**

**Context.** Each pending answer holds an HTTP connection. The SDK leaves the limit at the HTTP client's default of 100. In a load test at 12 requests
a second, requests waited up to 16.5 s (p95) to be accepted, while Looper's own page showed a server queue of 0.64 s for a run at that rate.

**Considered**

| Option | For | Against |
|---|---|---|
| Keep the default and cap requests at 100 | No change | An overlapped step has 128 attempts open |
| One larger pool | Simple | Long answers could hold up the heartbeats that keep the session alive |
| A larger pool each for sampling and everything else | Keeps the SDK's own separation | More open connections |

**Decision.** 512 connections in each of the SDK's two pools ([`connections.py`](../step_trace/connections.py)). A test checks that the pools stay separate.

**Cost.** A bigger pool may only move the queue to the server. The gain was measured in a load test and not in the training recipe.

## 4. Score a gain at more than one token limit

**Accepted, 29 December 2026, before the check was run.**

**Context.** The benchmark rose by 9.7 points when I had expected no clear change. The recipe scores a cut-off answer 0, so a model can gain by writing
better programs or by writing shorter answers.

**Considered**

| Option | For | Against |
|---|---|---|
| Report the gain at the recipe's limit | It is the recipe's benchmark | Can't tell the two apart |
| Drop the cut-off answers and compare the rest | Free | Keeps the problems the base model found easy |
| Run both models again with more room | Tests the explanation directly | About $2.30 of credit, and other limits change too |

**Decision.** Run both again at 2,048 and 6,144 tokens, and later at 16,384, with the [rule written first](../results/recheck_forecast.md).

**Cost.** A larger turn limit also needs a larger episode limit, so the runs differ in both. One training run can't show how often this happens.
