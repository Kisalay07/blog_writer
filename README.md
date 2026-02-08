# Advanced Blog Writing Agent (LangGraph + Groq + Tavily)

An end-to-end **advanced blog writer** built with **LangGraph** and **Groq**:
- Routes topic → decides if research is needed
- Pulls evidence via **Tavily**
- Plans an outline (tasks)
- Fans out workers to write each section
- Reduces into a single coherent Markdown doc
- Compiles citations into a **References** section (footnotes)
- Runs an editor + QA pass



---

## Project Structure

```
blog_writer_agent_groq/
  app.py
  bwa_backend.py
  requirements.txt
  .env.example
```

---

## Setup

### 1) Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Add environment variables
Create `.env` from `.env.example` and fill:
- `GROQ_API_KEY` (required)
- `TAVILY_API_KEY` (optional but recommended for research)

### 3) Run
```bash
streamlit run app.py
```

---

## Notes

### Structured output support
Groq models vary in tool/function-calling support. This project:
1) **tries** `with_structured_output()` first, then
2) **falls back** to JSON parsing using PydanticOutputParser

So it works even if your chosen model doesn't support tool-calling well.

### Change Groq model
Set in `.env`:
- `meta-llama/llama-4-scout-17b-16e-instruct` (default)

