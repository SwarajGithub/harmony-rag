# Harmony RAG

* This RAG methods deals with contradictory documents that gets retrieved. 
* It tells how to resolve them and keep the documents in harmony, so that, LLM gets a better picture.
* This is a Conflict-Aware Agentic RAG

## Harmony Flow

```mermaid
flowchart TD
    %% Entry & Initial Retrieval
    Start([User Query]) --> InitRet[1. Initial retrieval, 3x top n]
    InitRet --> ExtractQ[Extract entities from the question<br/>qwen3-8k]
    InitRet --> ExtractD[Extract entities from each document<br/>qwen3-8k]
    ExtractQ --> Context
    ExtractD --> Context[2. Context tools<br/>profile, location, or time when needed]
    Context --> Rank[Rerank using the question and its readings<br/>geographical, conceptual, technical]
    Rank --> Conflict{3. Conflict evaluator<br/>qwen3-8k}

    %% No conflict, or retries exhausted
    Conflict -- No conflict --> Share[Share the top n ranked documents]
    Conflict -- Conflict --> IncIter[iter = iter + 1]
    IncIter --> LoopStart{4. Max-iter evaluator<br/>iter > max_iter, max_iter = 3}
    LoopStart -- Yes --> Share
    LoopStart -- No --> Enrich[Write a follow-up search question<br/>from the conflict reason]
    Enrich --> FetchMore[Fetch more documents<br/>keep the earlier set, drop duplicate doc ids]
    FetchMore --> ExtractD

    %% Interactive question only after documents are ready
    Share --> ModeCheck{Interactive<br/>session?}
    ModeCheck -- No --> DOC[Serve documents]
    ModeCheck -- Yes --> AskUser([Ask one question<br/>qwen3-8k])
    AskUser -. User answer .-> Apply[Turn the answer into a search query<br/>reset iter = 0]
    Apply --> FetchMore

    %% Styling
    classDef terminal fill:#1e293b,stroke:#475569,color:#f8fafc,font-weight:bold
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f,font-weight:bold
    classDef process fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef fallback fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class Start,AskUser,DOC terminal
    class Conflict,LoopStart,ModeCheck decision
    class InitRet,ExtractQ,ExtractD,Context,Rank,IncIter,Enrich,FetchMore,Share,Apply process
```

Retrieval asks the vector store for 3× top n. The conflict evaluator and the documents that are served use the top n after reranking. The max-iter evaluator decides whether another pass is still allowed.

Question entities and document entities are extracted together. A phrase that can be read in more than one way keeps every reading. Current state can be the state the person resides in, and it can also be the present way or condition. The context step calls a tool only when the question or those entities need the user profile, the current location, or the current time. Reranking does not use those tool results. It scores each fetched document against the question and those readings on geographical, conceptual, and technical contradiction, and the highest scores are kept. A later pass extracts entities again only for the documents. The question entities stay. Newly fetched documents are appended to the earlier set, and a repeated doc id keeps the first copy.

A conflict starts another pass, up to max_iter. No conflict, or a retry count past max_iter, shares the ranked documents. Interactive mode asks one question only at that point. The answer goes to the model, which writes the next search query, keeps the earlier documents, resets the retry count, and runs the loop again. Non-interactive mode stops when the documents are shared.