# Forecasts: a shorter board in the 2048 prompt

Written before any run of `transfer/game2048.py compact`. Not edited afterwards.

The recipe sends the whole game history on every move, so what one move adds is paid for again on
every move after it. Each board is 109 tokens, mostly decimals and fields the prompt never
mentions. The short form keeps the two fields it does name, `info_state` and `legal_actions`, as
whole numbers. Nothing else changes: same boards, same seeds, greedy sampling, whole games.

Four arms: the untrained Qwen3.5-4B and the model trained with the fixed reward, each with the full
board and the short one. The trained model only ever saw the full form.

1. Prompt tokens per move fall by 25% to 40%.
2. Untrained model: the whole-game score does not change clearly (paired 95% interval holds 0).
3. Trained model: the same, though it was trained on the other form.
4. Refused moves per game do not change clearly for either.
