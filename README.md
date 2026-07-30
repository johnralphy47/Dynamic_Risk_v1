# Dynamic Risk

> An enterprise-grade, AI-powered Dynamic Risk Assessment platform built using LangGraph, Domain-Driven Design (DDD), and Clean Architecture.

---

# Problem Statement

Financial institutions, insurance companies, and enterprise risk teams rely on information from numerous sources—SEC filings, market data, news, macroeconomic indicators, internal documents, and quantitative models—to assess the risk profile of a company.

Today, this process is:

- Manual and time-consuming
- Difficult to scale
- Dependent on multiple disconnected systems
- Prone to inconsistent analysis
- Slow to respond to newly emerging risks

The goal of this project is to build an intelligent multi-agent system capable of automatically gathering, analyzing, and synthesizing information from multiple structured and unstructured data sources to produce an explainable, enterprise-ready risk assessment report.

---

# Solution

Dynamic Risk is an AI-powered multi-agent orchestration platform built using LangGraph.

The platform uses specialized AI agents that collaborate to:

- Collect enterprise data
- Retrieve SEC filings
- Analyze quantitative metrics
- Analyze macroeconomic factors
- Perform sentiment analysis
- Estimate Probability of Default (PD)
- Detect conflicting signals
- Generate a comprehensive investment/risk memo
- Support Human-in-the-Loop review before finalization

The architecture follows:

- Domain-Driven Design (DDD)
- Clean Architecture
- Provider-Service pattern
- Strongly typed domain models
- Modular AI agents
- Extensible data acquisition layer

---

# High-Level Architecture

```
                    User
                      │
                      ▼
                Data Agent
                      │
      ┌───────────────┼────────────────┐
      ▼               ▼                ▼
Research Agent   Quant Agent   Sentiment Agent
      │               │                │
      └───────────────┼────────────────┘
                      ▼
                Macro Agent
                      ▼
                 PD Agent
                      ▼
             Risk Synthesis Agent
                      ▼
           Conflict Resolution Agent
                      ▼
               Memo Generation Agent
                      ▼
             Human Review Agent
                      ▼
                     END
```

---

# Project Structure

```
dynamic-risk/

app.py
graph.py
state.py
config.py

agents/
services/
models/
prompts/
utils/
data/
```

---

# Current Implementation Status

## ✅ Phase 1 — LangGraph Foundation

Completed

- Project structure
- LangGraph workflow
- Shared application state
- Placeholder agents
- Graph execution
- Parallel execution synchronization

Status:

**Completed**

---

## ✅ Phase 2 — Domain Foundation

Completed

Implemented:

- Company domain model
- Company service
- Domain exceptions
- Strongly typed state

Status:

**Completed**

---

## ✅ Phase 3 — Infrastructure Layer

Completed

Implemented:

- Application configuration
- Shared HTTP client
- BaseService
- BaseProvider
- Provider architecture
- Dependency Injection
- Package organization

Status:

**Completed**

---

## ✅ Phase 4 — SEC Integration

Completed

Implemented:

- Filing domain models (SECFiling, SECFilings)
- SEC domain exceptions
- EdgarProvider (CIK normalization, EDGAR API, filing extraction, URL building)
- SECService
- Live SEC integration (verified with AAPL filings)

Status:

**Completed**


## ✅ Phase 5 — Document Acquisition

Completed

Implemented:

- SEC filing download (DocumentService, DocumentProvider)
- HTML retrieval with retry logic
- Local file storage (LocalStorageProvider)
- Metadata persistence (JSON per filing)
- Skip-if-exists version management

Status:

**Completed**


## ✅ Phase 6 — Research Pipeline (RAG)

Completed

Implemented:

- HTML document parsing (BeautifulSoup)
- Text cleaning and normalization
- Paragraph-aware chunking with overlap (ChunkingService)
- SEC section detection (Item 1, 1A, 7, 8, etc.)
- Embedding generation (SentenceTransformer, lazy-loaded)
- In-memory vector store with cosine similarity (InMemoryVectorStoreProvider)
- Semantic retrieval with ticker filtering (RetrievalService)
- End-to-end RAG pipeline (RAGService) wired into research_agent

Status:

**Completed**


## Phase 7 — External Data Sources

Implement

- Market Service
- News Service
- Internal Enterprise Data Service

---

## Phase 8 — AI Analysis Agents

Implement

- Research Agent
- Quant Agent
- Sentiment Agent
- Macro Agent
- Probability of Default Agent

---

## Phase 9 — Risk Intelligence

Implement

- Risk Synthesis
- Cross-agent reasoning
- Conflict detection
- Risk scoring

---

## Phase 10 — Report Generation

Implement

- Memo generation
- Executive summary
- Risk explanation
- Human review workflow

---

# Design Principles

The project follows the following architectural principles:

- Domain-Driven Design (DDD)
- Clean Architecture
- SOLID Principles
- Separation of Concerns
- Provider-Service Pattern
- Dependency Injection
- Immutable Domain Models
- Strong Typing
- Modular AI Agents
- Extensible Data Connectors

---

# Current Architecture

```
Agents
    │
    ▼
Services
    │
    ▼
Providers
    │
    ▼
External APIs
```

Domain models remain independent of all infrastructure components.

---

# Technology Stack

## AI

- LangGraph
- LangChain
- OpenAI / Azure OpenAI (planned)

## Backend

- Python 3.12+
- httpx

## Architecture

- Domain-Driven Design
- Clean Architecture
- Provider Pattern

## Data Sources

- SEC EDGAR
- Market APIs (planned)
- News APIs (planned)
- Internal Enterprise Data (planned)

---

# Development Progress

| Phase | Description | Status |
|--------|-------------|--------|
| Phase 1 | LangGraph Foundation | ✅ Complete |
| Phase 2 | Domain Models | ✅ Complete |
| Phase 3 | Infrastructure Layer | ✅ Complete |
| Phase 4 | SEC Integration | ✅ Complete |
| Phase 5 | Document Acquisition | ✅ Complete |
| Phase 6 | Research / RAG Pipeline | ✅ Complete |
| Phase 7 | External Data Sources | ⏳ Planned |
| Phase 8 | AI Analysis Agents | ⏳ Planned |
| Phase 9 | Risk Intelligence | ⏳ Planned |
| Phase 10 | Memo Generation & Human Review | ⏳ Planned |

---

# Vision

Dynamic Risk aims to become a production-grade enterprise platform capable of continuously monitoring companies, retrieving information from multiple trusted sources, reasoning across heterogeneous data, and producing transparent, explainable risk assessments with human oversight.## ✅ Phase 4 — SEC Integration

Completed

Implemented:

- Filing domain models (SECFiling, SECFilings)
- SEC domain exceptions
- EdgarProvider (CIK normalization, EDGAR API, filing extraction, URL building)
- SECService
- Live SEC integration (verified with AAPL filings)

Status:

**Completed**
