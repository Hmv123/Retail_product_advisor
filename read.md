
Overview

Retail Product Advisor is a Streamlit-based chat interface that connects users to an LLM-backed product recommendation assistant. The app is designed for quick, conversational product discovery and decision support in retail contexts (recommendations, comparisons, feature explanations, and short buying advice).

Core functionality (detailed)

- Session-based chat: A lightweight session identifier is collected from the user (username). The session ID is used to scope conversations and helps the LLM chain maintain context across multiple turns.

- Conversational context handling: The system maintains an in-memory chat history for the current browser session so the assistant can refer back to previous user messages during the same session.

- Natural language queries: Users submit free-text product or shopping queries (e.g., "What's the best budget laptop for programming under $800?", "Compare these two headphones for commuting"). The app sends these queries to the configured LLM chain and displays the returned advice.

- Response rendering: LLM responses are rendered as plain text in the UI. Responses can include recommendations, ranked lists, pros/cons, short comparisons, or next-step prompts (e.g., ask clarifying questions).

- Minimal UX safeguards: Input validation prevents submitting empty queries and a spinner indicates background processing while waiting for LLM results.

- Simple extensibility hooks: The app uses a pluggable LLM chain (the `conv_chain`) so you can adapt the provider, tuning, or prompt engineering externally, without changing the UI.

User-facing inputs and outputs

- Inputs:
	- Username (string): session identifier used for scoping.
	- Query text (string): free-text question or request.

- Outputs:
	- Assistant text (string): returned by the LLM; may contain lists, short bullet points, or suggestions.
	- Local session chat history (list of pairs): previously exchanged (user, assistant) entries displayed in order.

Functional requirements

Mandatory
- Python 3.8 or newer.
- Streamlit runtime to host the UI.
- A configured LLM chain with network access to the model provider (API key + provider client). The chain must accept a session identifier and return textual responses.

Recommended
- `streamlit` (tested with 1.20+)
- `langchain` or your chosen orchestration wrapper for building LLM chains
- Provider client (e.g., `openai` for OpenAI LLMs) compatible with the chain implementation
- `python-dotenv` for local environment configuration

Optional (for development and UX enhancements)
- A lightweight persistence layer (SQLite) for storing conversation history across sessions
- Monitoring/logging (Sentry or structured logs) for capturing errors and provider responses
- Rate-limiting layer to protect against abusive usage and excessive cost

Non-functional requirements

- Responsiveness: UI actions should provide immediate feedback (spinner, warnings). Long LLM calls should not freeze the UI.
- Privacy: API keys and secrets must never be committed. Uploaded or user-provided data forwarded to the LLM must be treated as potentially sensitive.
- Cost control: Implement basic mechanisms (quotas, rate limits, or soft warnings) to avoid runaway API usage.

Setup & environment (concise)

- Create and activate a Python virtual environment.
- Install runtime dependencies (example):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install streamlit langchain openai python-dotenv
```

- Populate `.env` with required provider keys (for example `OPENAI_API_KEY`).

Running the app

Start the Streamlit server from the repository root:

```powershell
streamlit run src\Prod_recommendation\app.py
```

