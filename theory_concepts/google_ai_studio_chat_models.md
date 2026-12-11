# Google AI Studio (`ChatGoogleGenerativeAI`) & Unified `google-genai` SDK

## Key Concepts
1. **Unified SDK (`langchain-google-genai` >= 4.0.0):**
   - Built on Google's consolidated `google-genai` Python SDK.
   - `ChatGoogleGenerativeAI` automatically routes to **Google AI Studio (Gemini Developer API)** when authenticated with `GOOGLE_API_KEY` and `GOOGLE_GENAI_USE_VERTEXAI` is unset/false, whereas setting `vertexai=True` or `GOOGLE_GENAI_USE_VERTEXAI=true` routes to GCP Vertex AI.
2. **Current AI Studio Models with Free Tier & Structured Outputs:**
   - `gemini-3.5-flash-lite`: Low-latency, cost-effective model (1M input / 65K output tokens) ideal for high-frequency Reviewer/Coder steps (`DEFAULT_MODEL` in `core/config.py`).
   - `gemini-4-hydrogen`: Flagship coding and agentic model (1M unified context window), selectable via `DEFAULT_MODEL=gemini-4-hydrogen` in `.env`.
   - Note: `gemini-2.5-flash` is deprecated and routes to `gemini-3.5-flash-lite`.
3. **Message Mapping & Structured Output:**
   - `SystemMessage` maps to `config.system_instruction`; `HumanMessage`/`AIMessage` map to `contents`. Always include at least one `HumanMessage`.
   - `.with_structured_output(PydanticModel)` enforces schema-validated responses (`ReviewerDirective`, `CoderOutput`, `ReviewerVerdict`).
