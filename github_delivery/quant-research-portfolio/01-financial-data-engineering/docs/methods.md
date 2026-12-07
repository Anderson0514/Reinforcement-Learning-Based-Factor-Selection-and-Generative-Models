# Methods: point-in-time data

For entity i and observation date s, let a be its release/revision timestamp and x(i,s,a) its value. At decision time t, the eligible set contains only a ≤ t. Among eligible records choose the latest observation s, then the latest release a for that s. An older observation's late revision must not displace a more recent known observation. Missing eligible data is not backfilled from the future.

For daily simple returns r_d, monthly compounded return is

$$R_m=\prod_{d\in m}(1+r_d)-1.$$

Aggregation moves high frequency to low frequency, not the reverse. A monthly observation does not become a daily observation by forward filling. Position net contracts = long contracts − short contracts. Signed position totals are not an assertion about future returns.

Limitations: small in-memory examples, no corporate actions, provider rate limits, exchange calendars, collection checkpoint or vintage database storage. The caller must establish accurate release and revision timestamps.