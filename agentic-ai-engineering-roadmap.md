Here are the broader concepts and topics you should learn to become a competent **Agentic AI Application Engineer**, with LangGraph as your primary orchestration framework.

## **Phase 1 — LangGraph fundamentals**

Understand how to construct and control AI workflows.

- Graph-based orchestration
- State management and state schemas
- Nodes and edges
- Conditional edges and routing
- Partial state updates
- Reducers and `Annotated`
- `MessagesState` and message management
- Graph compilation and execution
- Synchronous and asynchronous execution
- Streaming and graph visualization
- `Command` and `Send` APIs

## **Phase 2 — Agentic AI orchestration design patterns**

Understand how different AI systems are architected and when to use each pattern.

| Design pattern           | Example application            | Priority  |
| ------------------------ | ------------------------------ | --------- |
| Prompt Chaining          | Document processing pipeline   | Essential |
| Routing                  | Banking customer support       | Essential |
| Parallelization          | Multi-document analysis        | Essential |
| ReAct (Reason + Act)     | Tool-calling assistant         | Essential |
| Evaluator–Optimizer      | Code generation and review     | Essential |
| Orchestrator–Workers     | Dynamic research workflow      | Essential |
| Planner–Executor         | Complex task automation        | High      |
| Supervisor–Worker        | Multi-agent support system     | High      |
| Human-in-the-Loop        | Financial transaction approval | Essential |
| Agent Handoff            | Department-specific support    | High      |
| Hierarchical Multi-Agent | Software development platform  | Advanced  |

## **Phase 3 — Agent engineering**

Go beyond simply connecting an LLM to tools.

- Tool design and execution
- Structured outputs and schema validation
- Dynamic tool selection
- Tool access control
- Deterministic vs probabilistic decision-making
- Agent termination conditions
- Loop detection and prevention
- Execution budgets
- Context engineering
- Context window management
- Dynamic prompt construction
- Model selection and fallback

## **Phase 4 — State, memory and persistence**

Make agents capable of maintaining context and recovering from interruptions.

- Short-term vs long-term memory
- Checkpointing
- Thread and session management
- Persistent state using databases
- Conversation history management
- Message trimming and summarization
- Durable execution
- State recovery and replay
- Time travel and debugging
- Human intervention and execution resumption

## **Phase 5 — Reliability and fault tolerance**

This is where we move from working prototypes towards production-grade applications.

| Engineering concept       | Problem it solves                               |
| ------------------------- | ----------------------------------------------- |
| Retry policies            | Temporary provider or network failures          |
| Exponential backoff       | Overloading failing services                    |
| Timeouts                  | Unresponsive tools and models                   |
| Idempotency               | Duplicate payments or tool execution            |
| Circuit breakers          | Cascading service failures                      |
| Fallback mechanisms       | Model or service unavailability                 |
| Concurrency control       | Simultaneous conflicting operations             |
| State consistency         | Conflicting parallel state updates              |
| Partial failure handling  | One worker failing in a larger workflow         |
| Graceful degradation      | Providing limited functionality during failures |
| Compensating transactions | Recovering from partially completed operations  |

## **Phase 6 — Agentic AI security**

Prevent agents from performing unintended or unauthorized operations.

- Prompt injection
- Indirect prompt injection
- Input and output guardrails
- Tool argument validation
- Authentication and authorization
- Least privilege principle
- Sensitive data protection
- Human approval for critical operations
- Sandboxed tool execution
- Trust boundaries
- Audit logging
- Prevention of excessive agent autonomy

## **Phase 7 — Multi-agent system engineering**

Understand the actual engineering challenges of coordinating multiple agents.

- Agent responsibility and specialization
- Agent-to-agent communication
- Shared vs isolated state
- Task decomposition
- Task delegation
- Dynamic worker creation
- Subgraphs and modular workflows
- Context isolation
- Parallel agent execution
- Agent coordination and synchronization
- Error propagation between agents
- Multi-agent termination conditions
- When not to use multi-agent architectures

## **Phase 8 — Testing, evaluation and observability**

Learn how to prove that your agentic system actually works.

- Unit testing individual nodes
- Integration testing graphs
- Mocking LLMs and tools
- Testing execution paths
- Failure simulation
- Golden datasets
- LLM-as-a-Judge evaluation
- Tool-calling accuracy
- Task completion rate
- Trajectory evaluation
- Regression testing
- LangSmith tracing
- Latency monitoring
- Token and cost monitoring

## **Phase 9 — Performance and cost optimization**

Make applications economically viable and responsive.

- Reducing unnecessary LLM calls
- Parallel vs sequential execution
- Model routing based on task complexity
- Prompt optimization
- Response caching
- Semantic caching
- Token budget management
- Context compression
- Async I/O
- Rate limiting
- Backpressure
- Latency vs accuracy vs cost trade-offs

## **Phase 10 — Production architecture and deployment**

Integrate agentic workflows into real software systems.

- FastAPI and LangGraph integration
- Stateless APIs with stateful agents
- Server-Sent Events (SSE)
- Streaming tool execution
- Client disconnection and cancellation
- Background task processing
- Message queues
- Database integration
- Connection pooling
- Horizontal scaling
- Session isolation
- Docker and cloud deployment
- CI/CD for AI applications
- Workflow versioning

## **Recommended learning priority**

**Level 1 — Foundation**

Graph fundamentals, state, routing, prompt chaining

**Level 2 — Agent development**

ReAct, tool calling, structured outputs, evaluators, execution control

**Level 3 — Stateful applications**

Persistence, memory, checkpointing, human-in-the-loop

**Level 4 — Production engineering**

Reliability, idempotency, concurrency, security, testing

**Level 5 — Advanced architecture**

Multi-agent systems, distributed execution, scaling and optimization

## **Projects we will build throughout the course**

| Mini-project                       | Primary engineering objective    |
| ---------------------------------- | -------------------------------- |
| Customer support processor         | Sequential orchestration         |
| Banking support assistant          | Intelligent routing              |
| Tool-calling shopping assistant    | Controlled autonomy              |
| AI code reviewer                   | Feedback loops                   |
| Document analysis engine           | Parallel execution               |
| Loan application assistant         | Persistent state                 |
| Refund processing agent            | Human approval                   |
| Payment processing agent           | Idempotency and failure recovery |
| Autonomous research assistant      | Planning and execution           |
| Multi-agent support platform       | Agent coordination               |
| Production-grade banking assistant | Bringing everything together     |

**Our guiding engineering principle throughout the course:**

The LLM should handle uncertainty, reasoning and interpretation. Conventional software should handle security, business rules, transactions and system guarantees.

LangGraph coordinates these two worlds. You don't need to master every LangGraph API, but you should understand the engineering problems well enough to select the appropriate architecture and implement it using its core primitives.
