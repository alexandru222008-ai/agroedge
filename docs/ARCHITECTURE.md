# System architecture

```mermaid
flowchart TD
    A[Leaf image from camera or file] --> B[Resize and normalize]
    B --> C[Offline image classifier]
    C --> D[Class scores]
    D --> E[Screening result with uncertainty disclaimer]
    E --> F[Human review by grower or agronomist]
    F --> G[Optional scouting record]
    G --> H[Local CSV export]
    I[Field measurements and verified costs] --> J[Scenario calculator]
    J --> K[Estimated area and cost difference]
    L[Dataset manifest] --> M[Training pipeline]
    M --> N[Three model architectures]
    N --> O[Validation-based model selection]
    O --> P[Held-out test metrics]
    O --> Q[CPU compression benchmark]
```

All user records remain local in the prototype. No GPS or cloud upload is enabled.
