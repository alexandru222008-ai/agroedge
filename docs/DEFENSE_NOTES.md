# Defense notes — use measured results only

## Three-minute pitch structure
1. Problem (25 s): explain the connectivity and scouting problem using a sourced local example.
2. Research question (25 s): can lightweight image models support offline preliminary screening?
3. Method (45 s): dataset, leakage controls, three architectures, held-out test, CPU benchmark.
4. Results (45 s): measured macro-F1, per-class recall, confusion matrix, model size, median/p95 latency, uncertainty.
5. Economic relevance (25 s): locally sourced costs; distinguish scenario estimates from observed savings.
6. Limitations and conclusion (15 s): domain shift, false negatives, agronomist confirmation.

## Questions to prepare
- Why these three architectures?
- How did you prevent train/test leakage?
- Why macro-F1 instead of accuracy alone?
- What exactly was quantized, and why is it not full INT8?
- Were latency tests run on real images and what hardware/runtime was used?
- How many independent plants/plots are represented? Why are repeated inferences not independent samples?
- How are false negatives and uncertain predictions handled?
- What is the source of every economic assumption?
- What evidence supports performance on Moldovan varieties and field conditions?
- What work did you personally design, implement, test, and interpret?

Never memorize unsupported numbers. If an experiment has not been run, say so and explain the planned method.
