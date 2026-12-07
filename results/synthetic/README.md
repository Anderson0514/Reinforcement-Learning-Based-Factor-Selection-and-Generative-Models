# Synthetic smoke test — no market data

Data: seed 2026, 280 fictional trading observations and 16 fictional assets. Generation: seed 123, 30 episodes, depth 2–3, top 3. Screening: seeds 0 and 1, 2 episodes each, 292 IDs, 70% train. Portfolio: Coqueret-style ranking, top 5, 20-day lookback, weekly rebalancing, SciPy HiGHS because CVXPY was unavailable. Same commands as repository README. Test run: 11 passed, 1 skipped (CVXPY). The outputs do not establish strategy validity or relative model performance.
