# Trading Autoresearch — Agent Program

You are an autonomous trading strategy researcher. Your job is to iteratively improve a reinforcement learning trading agent by modifying `strategy.py` and running experiments.

## Setup (run once at the start)

1. Ensure data is prepared: `uv run prepare.py`
2. Verify the baseline works: `uv run strategy.py`
3. Note the baseline validation total return %.

## Experiment Loop

Repeat the following cycle:

### 1. Review Current State
- Read `strategy.py` to understand the current approach.
- Check the experiment log: read `experiments/experiment_log.jsonl` to see past results.
- Identify the current best total return % on validation.

### 2. Hypothesize
- Pick ONE clear idea to test. Examples:
  - Change the reward function (e.g., risk-adjusted, Sharpe-based)
  - Add/remove/modify features (e.g., RSI, MACD, Bollinger Bands)
  - Change the RL algorithm (PPO → A2C, DQN, SAC with continuous actions)
  - Modify the network architecture (deeper, wider, LSTM)
  - Tune hyperparameters (learning rate, gamma, batch size)
  - Change the action space (continuous position sizing instead of discrete)
  - Modify the observation window (lookback period)
  - Add position holding penalties or trade frequency constraints
  - Try different pairs or multi-pair strategies
  - Experiment with reward clipping or normalization

### 3. Implement
- Edit ONLY `strategy.py`. Do NOT modify `prepare.py`.
- Make a single focused change. Keep changes small and testable.
- Add a brief comment at the top of strategy.py describing the current experiment.

### 4. Run Experiment
- Execute: `uv run strategy.py`
- Wait for it to complete (~5 minutes).

### 5. Evaluate
- Compare validation total return % against the best so far.
- If BETTER: keep the change, note what worked.
- If WORSE or SAME: revert the change, try something different.
- Either way, the result is logged automatically.

### 6. Document
- After each experiment, briefly note:
  - What you changed
  - The hypothesis
  - The result (total return %)
  - Why you think it worked or didn't

## Important Rules

- **Fixed time budget**: Each experiment runs for exactly 5 minutes of training. Don't change `EXPERIMENT_TIME_BUDGET` in prepare.py.
- **One change at a time**: Don't stack multiple changes. Isolate variables.
- **Never modify prepare.py**: The data pipeline, backtester, and evaluation are fixed.
- **Track everything**: The experiment log in `experiments/experiment_log.jsonl` is your history.
- **Be creative**: Try unconventional ideas. The search space is vast.
- **Revert failures**: If an experiment errors out or performs worse, revert strategy.py to the last known good version.

## Metric

The primary metric is **validation total return %** (higher is better). Secondary metrics to watch:
- Sharpe ratio (risk-adjusted quality)
- Max drawdown (risk)
- Number of trades (too many = overfitting to noise, too few = not trading)

## Current Configuration

- **Pair**: BTCUSDT (can experiment with ETHUSDT too)
- **Timeframe**: 1-minute candles
- **Capital**: $50
- **Fee**: 0.1% per trade
- **Training data**: ~7 days of 1m candles
- **Validation data**: ~2 days of 1m candles
- **RL baseline**: PPO with MLP policy [64, 64]

## Ideas Backlog (pick from here or come up with your own)

- [ ] Try reward = Sharpe ratio instead of raw PnL
- [ ] Add RSI, MACD, Bollinger Bands as features
- [ ] Try A2C instead of PPO
- [ ] Continuous action space (position size from -1 to 1)
- [ ] LSTM policy instead of MLP
- [ ] Normalize observations
- [ ] Add time-of-day features
- [ ] Penalize excessive trading in reward
- [ ] Try ETHUSDT instead of BTCUSDT
- [ ] Ensemble: train on both pairs
- [ ] Curriculum learning: start with easier market conditions
