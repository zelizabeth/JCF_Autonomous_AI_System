```mermaid

flowchart TD
    U[User] <--> UI[Streamlit User Interface]

    subgraph AG["AI Agent System"]
        M["Middleware Stack<br/>1. PII Protection<br/>2. Summarization<br/>3. Model and Tool Limits<br/>4. Human-in-the-Loop<br/>5. Model Retry<br/>6. Tool Error Handling and Retry<br/>7. Telemetry"]

        S[Supervisor Agent]
        MS[MemorySaver]
        H["Human Approval<br/>Approve / Edit / Reject / Respond"]

        M <--> S
        S <--> MS
        M -->|Pause| H
        H -->|Resume| M

        S <-->|Delegation| T[Traffic Fine Specialist]
        S <-->|Delegation| C[Crime Statistics Analyst]
        S <--> R[Wanted and Missing Persons Search]
        S -->|Reviewed actions| A[Simulated Action Tools]

        T <--> TT[Traffic Fine Tools]
        C <--> CT[Crime Statistics Tools]
    end

    UI <--> M
    H <--> UI

    subgraph DATA["Data Processing and Storage"]
        P[JCF PDF Documents]
        B[Baseline RAG Pipeline]
        D[Docling RAG Pipeline]
        E[Structured Table Extraction]
        BC[(Baseline ChromaDB)]
        DC[(Docling ChromaDB)]
        CSV[(CSV Files)]

        P --> B --> BC
        P --> D --> DC
        P --> E --> CSV
    end

    TT --> CSV
    CT --> CSV
    TT --> BC
    TT --> DC
    CT --> BC
    CT --> DC
    R --> BC
    R --> DC

    A --> L[(Action Logs)]

    classDef interface fill:#e3efff,stroke:#244a80,color:#111
    classDef agent fill:#e5f4e9,stroke:#36734b,color:#111
    classDef safety fill:#fff1d6,stroke:#a67924,color:#111
    classDef data fill:#f0f0f0,stroke:#666,color:#111

    class U,UI interface
    class S,T,C,TT,CT,R agent
    class M,H,MS,A safety
    class P,B,D,E,BC,DC,CSV,L data

```
