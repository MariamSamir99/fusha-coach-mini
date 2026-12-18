# Latency - one request at a time, CPU

Measured by `python -m member_d.integration_test --latency 50` on 50 held-out clips (after preprocessing: median 0.58 s, max 1.08 s of audio).
Machine: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, 8 logical CPUs, Windows. Model load at start-up (once): 8.2 s.

| stage | mean ms | p95 ms |
|---|---|---|
| preprocess | 0.5 | 0.8 |
| inference | 278.6 | 467.7 |
| features | 0.6 | 0.7 |
| classify | 0.7 | 1.1 |
| total | 280.4 | 470.0 |
