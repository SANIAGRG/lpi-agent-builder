# Agent Builder Agent 🤖→🤖

**LPI Level 3 Submission — Track A: Agent Builders**
**Author:** Sania Gurung · [@SANIAGRG](https://github.com/SANIAGRG)

---

## What This Is

Most agents answer questions.
**This agent's output is another agent.**

You describe the kind of digital twin you want to build.
The Agent Builder Agent:
1. Queries **5 LPI tools** to understand your domain
2. Detects your industry and primary SMILE phase automatically
3. Recommends the right local Ollama model for your use case
4. **Generates a fully customised `agent.py`** with:
   - The right LPI tool calls pre-filled
   - Every decision commented with which LPI tool informed it
   - A cited, explainable answer structure baked in from the start

```
You → "I want a health monitoring twin for ICU patients"
         ↓
  Agent Builder Agent
  queries 5 LPI tools
         ↓
  generated_agent_health_monitoring_twin_for_icu.py  ← ready to run
```

---

## Why It's a Meta-Agent

The README explicitly introduces A2A (Agent-to-Agent Protocol):
> *"A2A tells you what exists; MCP lets you use it."*

This agent doesn't just use the LPI — it **produces agents that use the LPI**.
It includes a full A2A Agent Card (`agent.json`) describing its own capabilities
so other agents can discover and invoke it.

An agent that describes and generates other agents *is* A2A in practice.

---

## LPI Tools Used

| Tool | Why |
|------|-----|
| `smile_overview` | Maps the use case to SMILE phases |
| `query_knowledge` | Retrieves domain-specific knowledge entries |
| `get_case_studies` | Finds relevant industry examples |
| `get_insights` | Gets scenario-specific implementation advice |
| `smile_phase_detail` | Deep-dives the most relevant SMILE phase |

**5 of 7 tools queried.** Every result is tracked in the provenance log.

---

## Explainability

Every generated file contains comments like:

```python
# [SOURCE: LPI/query_knowledge] — domain knowledge for healthcare
# [SOURCE: LPI/get_insights] — implementation advice for healthcare
# [SOURCE: LPI/smile_phase_detail] — deep-dive on "data_integration"
```

The builder agent itself prints a full provenance log after every run,
showing exactly which tool provided which decision.

This is the core requirement:
> *"Cite which LPI tools and data it used — explainable AI means the user traces every part of the answer."*

---

## Quickstart

### Prerequisites
```bash
# 1. Build the LPI server (in lpi-developer-kit/)
npm install && npm run build

# 2. Start Ollama
ollama serve

# 3. Pull a model
ollama pull qwen2.5:5b
```

### Run the Agent Builder
```bash
# Clone this repo
git clone https://github.com/SANIAGRG/lpi-agent-builder.git
cd lpi-agent-builder

# No pip install needed — stdlib only

python agent_builder_agent.py "health monitoring twin for ICU patients"
```

### What You Get
```
═══════════════════════════════════════════════════════════
  🤖 AGENT BUILDER AGENT — LPI Level 3
     Author: Sania Gurung (SANIAGRG)
═══════════════════════════════════════════════════════════

  Use case: health monitoring twin for ICU patients
  Industry: healthcare
  Primary SMILE phase: data_integration
  Recommended model: qwen2.5:5b

🔍 Querying LPI tools...

  [1/5] smile_overview — loading SMILE framework... ✅
  [2/5] query_knowledge — searching... ✅
  [3/5] get_case_studies — fetching 'healthcare'... ✅
  [4/5] get_insights — scenario-specific advice... ✅
  [5/5] smile_phase_detail — deep-diving 'data_integration'... ✅

⚙️  Generating your customised agent...

📚 PROVENANCE — Every decision traced to its LPI source
────────────────────────────────────────────────────────
[1] Tool: smile_overview    Finding: Full SMILE methodology...
[2] Tool: query_knowledge   Finding: Domain knowledge entries...
[3] Tool: get_case_studies  Finding: Case studies for healthcare...
[4] Tool: get_insights      Finding: Implementation advice...
[5] Tool: smile_phase_detail Finding: Phase data_integration...

✅  AGENT GENERATED: generated_agent_health_monitoring_twin_for_icu.py
```

Then run your generated agent:
```bash
python generated_agent_health_monitoring_twin_for_icu.py \
  "What data should I collect first for an ICU monitoring twin?"
```

---

## Try Different Domains

```bash
python agent_builder_agent.py "smart building energy optimisation"
python agent_builder_agent.py "crop yield prediction for wheat farmers"
python agent_builder_agent.py "real-time threat detection for campus security"
python agent_builder_agent.py "student performance tracking for online learning"
```

Each produces a different agent with different tool calls, different SMILE phase focus,
and a different recommended Ollama model — all explained.

---

## File Structure

```
lpi-agent-builder/
├── agent_builder_agent.py   ← The meta-agent (run this)
├── agent.json               ← A2A Agent Card (bonus)
├── README.md                ← This file
└── generated_agent_*.py     ← Output files (gitignored)
```

---

## No External Dependencies

Everything runs on Python stdlib + `node` (for the LPI server).
No `pip install` required. Just Python 3.10+ and Node 18+.

---

## Connection to My Other Work

My [Symbiotex](https://github.com/SANIAGRG) project (presented at AI Summit 2026)
generates structured JSON reports consumed by downstream layers.

This agent applies the same pattern to the LPI:
structured, cited, machine-readable output designed to feed into the next layer.
The difference is the output *is executable code*, not just data.

---

## License

MIT

Signed-off-by: Sania Gurung <saniagurung5452@gmail.com>
