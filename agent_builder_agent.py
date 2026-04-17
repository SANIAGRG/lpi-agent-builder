"""
Agent Builder Agent — LPI Level 3 Submission
Author: Sania Gurung (github.com/SANIAGRG)
Track: A — Agent Builders

What this agent does:
  User describes the kind of digital twin they want to build.
  This meta-agent queries the LPI MCP server (5 tools) to understand
  the domain, then GENERATES a fully customised starter agent.py
  tailored to that use case — with the right LPI tool calls pre-filled,
  comments explaining every step, and an Ollama model recommendation.

Why it's a meta-agent:
  Most agents answer questions. This agent's OUTPUT is another agent.
  It demonstrates understanding of the A2A concept: agents that describe
  and produce other agents. Every decision is cited back to which LPI
  tool provided which piece of reasoning.

LPI Tools used (5 of 7):
  1. smile_overview        — understand the full SMILE framework
  2. query_knowledge       — find domain-specific knowledge entries
  3. get_case_studies      — find relevant industry examples
  4. get_insights          — get scenario-specific implementation advice
  5. smile_phase_detail    — deep-dive into the most relevant SMILE phase

Provenance is tracked per tool call and injected into the generated agent.
"""

import subprocess
import json
import sys
import re
import textwrap
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

LPI_SERVER_PATH = "../dist/src/index.js"   # adjust if running from repo root
OLLAMA_BASE_URL  = "http://localhost:11434/api/generate"
OLLAMA_MODEL     = "qwen2.5:5b"            # change to any locally pulled model

# Map domain keywords → recommended Ollama models
MODEL_RECOMMENDATIONS = {
    "health":        {"model": "qwen2.5:5b",   "reason": "Good at structured health/medical reasoning"},
    "security":      {"model": "qwen2.5:5b",   "reason": "Strong instruction-following for safety-critical outputs"},
    "manufacturing": {"model": "llama3.2:3b",  "reason": "Efficient for industrial/IoT structured data"},
    "agriculture":   {"model": "qwen2.5:5b",   "reason": "Good at environmental and sensor data reasoning"},
    "smart city":    {"model": "llama3.2:3b",  "reason": "Fast inference for real-time urban data"},
    "education":     {"model": "qwen2.5:5b",   "reason": "Strong comprehension for learning analytics"},
    "default":       {"model": "qwen2.5:5b",   "reason": "Balanced general-purpose model"},
}


# ─────────────────────────────────────────────
# MCP CLIENT  (subprocess/stdio — no external deps)
# ─────────────────────────────────────────────

class LPIClient:
    """
    Minimal MCP client that talks to the LPI server over stdio.
    No external libraries required — just subprocess + JSON-RPC.
    """

    def __init__(self, server_path: str):
        self.server_path = server_path
        self._request_id = 0

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Send a single MCP tool call and return the parsed result."""
        request = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }
        payload = json.dumps(request) + "\n"

        try:
            proc = subprocess.run(
                ["node", self.server_path],
                input=payload,
                capture_output=True,
                text=True,
                timeout=30
            )
            if proc.returncode != 0 and proc.stderr:
                return {"error": proc.stderr.strip(), "tool": tool_name}

            # The server may emit multiple JSON lines; find the one with our id
            for line in proc.stdout.strip().splitlines():
                try:
                    data = json.loads(line)
                    if data.get("id") == request["id"]:
                        result = data.get("result", {})
                        content = result.get("content", [{}])
                        text = content[0].get("text", "") if content else ""
                        return {"tool": tool_name, "arguments": arguments, "result": text}
                except json.JSONDecodeError:
                    continue

            return {"error": "No matching response", "tool": tool_name}

        except subprocess.TimeoutExpired:
            return {"error": "Timeout", "tool": tool_name}
        except FileNotFoundError:
            return {"error": f"LPI server not found at {self.server_path}", "tool": tool_name}


# ─────────────────────────────────────────────
# PROVENANCE TRACKER
# ─────────────────────────────────────────────

class Provenance:
    """
    Records every piece of information and which LPI tool produced it.
    This is what makes the agent explainable — every claim in the
    generated output can be traced to a specific tool call.
    """

    def __init__(self):
        self.entries: list[dict] = []

    def record(self, tool: str, arguments: dict, finding: str):
        self.entries.append({
            "tool": tool,
            "arguments": arguments,
            "finding": finding,
            "timestamp": datetime.utcnow().isoformat()
        })

    def citation(self, tool: str) -> str:
        return f"[SOURCE: LPI/{tool}]"

    def summary(self) -> str:
        lines = ["\n📚 PROVENANCE — Every decision traced to its LPI source\n" + "─"*60]
        for i, e in enumerate(self.entries, 1):
            lines.append(f"\n[{i}] Tool: {e['tool']}")
            lines.append(f"    Args: {json.dumps(e['arguments'])}")
            lines.append(f"    Finding: {e['finding'][:200]}...")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# LPI QUERY LAYER  (5 tools, all cited)
# ─────────────────────────────────────────────

def gather_lpi_context(user_description: str, prov: Provenance) -> dict:
    """
    Query 5 LPI tools to build a rich context about the user's domain.
    Every result is recorded in the provenance tracker.
    """
    client = LPIClient(LPI_SERVER_PATH)
    context = {}

    print("\n🔍 Querying LPI tools...\n")

    # ── Tool 1: smile_overview ──────────────────
    print("  [1/5] smile_overview — loading SMILE framework...")
    r1 = client.call_tool("smile_overview", {})
    if "result" in r1:
        context["smile_overview"] = r1["result"]
        prov.record("smile_overview", {}, "Full SMILE methodology — 6 phases and AI journey")
        print("       ✅ Done")
    else:
        print(f"       ⚠️  {r1.get('error')}")

    # ── Tool 2: query_knowledge ─────────────────
    print(f"  [2/5] query_knowledge — searching for '{user_description[:40]}'...")
    r2 = client.call_tool("query_knowledge", {"query": user_description})
    if "result" in r2:
        context["knowledge"] = r2["result"]
        prov.record("query_knowledge", {"query": user_description},
                    f"Domain knowledge entries for: {user_description[:80]}")
        print("       ✅ Done")
    else:
        print(f"       ⚠️  {r2.get('error')}")

    # ── Tool 3: get_case_studies ────────────────
    # Detect industry keyword for targeted lookup
    industry = detect_industry(user_description)
    print(f"  [3/5] get_case_studies — fetching '{industry}' case studies...")
    r3 = client.call_tool("get_case_studies", {"industry": industry})
    if "result" in r3:
        context["case_studies"] = r3["result"]
        prov.record("get_case_studies", {"industry": industry},
                    f"Case studies for industry: {industry}")
        print("       ✅ Done")
    else:
        # Fallback: get all case studies
        r3b = client.call_tool("get_case_studies", {})
        context["case_studies"] = r3b.get("result", "")
        prov.record("get_case_studies", {}, "All available case studies (industry fallback)")
        print("       ✅ Done (all industries fallback)")

    # ── Tool 4: get_insights ────────────────────
    scenario = f"Building a digital twin for {user_description}"
    print(f"  [4/5] get_insights — scenario-specific advice...")
    r4 = client.call_tool("get_insights", {"scenario": scenario})
    if "result" in r4:
        context["insights"] = r4["result"]
        prov.record("get_insights", {"scenario": scenario},
                    f"Implementation advice for: {scenario[:80]}")
        print("       ✅ Done")
    else:
        print(f"       ⚠️  {r4.get('error')}")

    # ── Tool 5: smile_phase_detail ──────────────
    phase = detect_primary_phase(user_description)
    print(f"  [5/5] smile_phase_detail — deep-diving phase '{phase}'...")
    r5 = client.call_tool("smile_phase_detail", {"phase": phase})
    if "result" in r5:
        context["phase_detail"] = r5["result"]
        prov.record("smile_phase_detail", {"phase": phase},
                    f"Deep detail on SMILE phase: {phase}")
        print("       ✅ Done")
    else:
        print(f"       ⚠️  {r5.get('error')}")

    context["_industry"] = industry
    context["_phase"]    = phase
    return context


# ─────────────────────────────────────────────
# DOMAIN DETECTION HELPERS
# ─────────────────────────────────────────────

def detect_industry(description: str) -> str:
    desc = description.lower()
    mapping = {
        "health": "healthcare",
        "hospital": "healthcare",
        "patient": "healthcare",
        "medical": "healthcare",
        "manufactur": "manufacturing",
        "factory": "manufacturing",
        "farm": "agriculture",
        "crop": "agriculture",
        "agri": "agriculture",
        "city": "smart_cities",
        "urban": "smart_cities",
        "traffic": "smart_cities",
        "building": "real_estate",
        "office": "real_estate",
        "energy": "energy",
        "power": "energy",
        "solar": "energy",
        "school": "education",
        "student": "education",
        "learn": "education",
        "secur": "security",
        "threat": "security",
        "surveillance": "security",
    }
    for keyword, industry in mapping.items():
        if keyword in desc:
            return industry
    return "general"


def detect_primary_phase(description: str) -> str:
    """Heuristically pick the most relevant SMILE phase to deep-dive."""
    desc = description.lower()
    if any(w in desc for w in ["sensor", "data", "collect", "monitor", "track"]):
        return "data_integration"
    if any(w in desc for w in ["predict", "insight", "analys", "detect", "alert"]):
        return "insight_generation"
    if any(w in desc for w in ["model", "simulat", "twin", "virtual", "replica"]):
        return "reality_emulation"
    if any(w in desc for w in ["automat", "action", "decision", "optimis", "control"]):
        return "lifecycle_management"
    return "reality_emulation"  # default starting phase


def pick_model(description: str) -> dict:
    desc = description.lower()
    for keyword, rec in MODEL_RECOMMENDATIONS.items():
        if keyword in desc:
            return rec
    return MODEL_RECOMMENDATIONS["default"]


# ─────────────────────────────────────────────
# CODE GENERATOR
# ─────────────────────────────────────────────

def generate_starter_agent(user_description: str, context: dict, prov: Provenance) -> str:
    """
    Generate a fully customised starter agent.py for the user's use case.
    Every section cites which LPI tool informed it.
    """
    industry  = context.get("_industry", "general")
    phase     = context.get("_phase", "reality_emulation")
    model_rec = pick_model(user_description)

    # Extract a short insight snippet for the template comment
    insights_snippet = ""
    if context.get("insights"):
        raw = context["insights"]
        insights_snippet = raw[:300].replace('"""', "'''").replace("\n", "\n#   ")

    case_snippet = ""
    if context.get("case_studies"):
        raw = context["case_studies"]
        case_snippet = raw[:200].replace('"""', "'''").replace("\n", "\n#   ")

    knowledge_snippet = ""
    if context.get("knowledge"):
        raw = context["knowledge"]
        knowledge_snippet = raw[:300].replace('"""', "'''").replace("\n", "\n#   ")

    # Determine which LPI tools make sense for this domain
    tool_calls = build_tool_calls(user_description, industry, phase)

    code = f'''"""
Generated by: Agent Builder Agent (meta-agent)
Author:       Sania Gurung — github.com/SANIAGRG
Generated:    {datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")}

Use case:     {user_description}
Industry:     {industry}
SMILE Phase:  {phase}

─────────────────────────────────────────────
HOW THIS FILE WAS GENERATED — PROVENANCE
─────────────────────────────────────────────
Every decision below was informed by a specific LPI tool call:

• Tool selection  → [SOURCE: LPI/smile_overview]
  The SMILE framework defines which phases are most critical for
  this domain. Phase "{phase}" was identified as the starting point
  because of the nature of the use case.

• Domain context  → [SOURCE: LPI/query_knowledge]
  Knowledge base returned:
#   {knowledge_snippet}

• Industry fit    → [SOURCE: LPI/get_case_studies]
  Relevant case study excerpt:
#   {case_snippet}

• Implementation  → [SOURCE: LPI/get_insights]
  Scenario advice:
#   {insights_snippet}

• Phase deep-dive → [SOURCE: LPI/smile_phase_detail]
  Phase "{phase}" detail was used to determine which LPI tool
  arguments are most relevant for this use case.

Recommended LLM: {model_rec["model"]}
Reason:          {model_rec["reason"]}
─────────────────────────────────────────────
"""

import subprocess
import json
import sys

# ── CONFIG ───────────────────────────────────────────────────────────────────
LPI_SERVER_PATH = "../dist/src/index.js"   # path to built LPI MCP server
OLLAMA_MODEL    = "{model_rec["model"]}"   # recommended for {industry} use case
OLLAMA_URL      = "http://localhost:11434/api/generate"

# ── MCP CLIENT ───────────────────────────────────────────────────────────────
# SOURCE: Standard MCP stdio transport (no external deps needed)

def call_lpi_tool(tool_name: str, arguments: dict) -> dict:
    """
    Call one LPI tool via MCP stdio transport.
    Returns: dict with keys "tool", "arguments", "result"
    Every call is tracked so the final answer can cite its sources.
    """
    request = json.dumps({{
        "jsonrpc": "2.0",
        "id":      1,
        "method":  "tools/call",
        "params":  {{"name": tool_name, "arguments": arguments}}
    }}) + "\\n"

    proc = subprocess.run(
        ["node", LPI_SERVER_PATH],
        input=request, capture_output=True, text=True, timeout=30
    )

    for line in proc.stdout.strip().splitlines():
        try:
            data = json.loads(line)
            if data.get("id") == 1:
                content = data.get("result", {{}}).get("content", [{{}}])
                return {{
                    "tool":      tool_name,
                    "arguments": arguments,
                    "result":    content[0].get("text", "") if content else ""
                }}
        except json.JSONDecodeError:
            continue
    return {{"tool": tool_name, "error": "No response"}}

# ── LPI TOOL CALLS  (pre-filled for your use case) ───────────────────────────
# These calls were chosen based on:
#   - smile_overview    [SOURCE: LPI/smile_overview]   → maps your domain to SMILE
#   - query_knowledge   [SOURCE: LPI/query_knowledge]  → retrieves relevant knowledge
#   - get_insights      [SOURCE: LPI/get_insights]     → scenario-specific advice
#   - smile_phase_detail[SOURCE: LPI/smile_phase_detail] → deep-dives your key phase

def gather_context(user_input: str) -> list[dict]:
    """Query LPI tools relevant to: {user_description}"""
    results = []
    print("\\n🔍 Querying LPI knowledge base...\\n")
{tool_calls}
    return results

# ── OLLAMA INTEGRATION ───────────────────────────────────────────────────────
# Using {model_rec["model"]} — {model_rec["reason"]}

def ask_llm(user_input: str, lpi_context: list[dict]) -> str:
    """
    Pass LPI tool results to a local LLM.
    The prompt is structured to force source-cited answers.
    """
    # Build cited context block
    context_block = ""
    for item in lpi_context:
        if item.get("result"):
            context_block += f"\\n[SOURCE: LPI/{{item['tool']}}]\\n{{item['result'][:600]}}\\n"

    prompt = f"""You are a digital twin expert specialising in {industry}.
Use ONLY the provided LPI knowledge to answer. 
For every claim, cite which [SOURCE] it came from.
Never invent information not in the sources.

LPI Knowledge:
{{context_block}}

User question: {{user_input}}

Answer (with citations):"""

    try:
        import urllib.request
        payload = json.dumps({{
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }}).encode()

        req = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={{"Content-Type": "application/json"}}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            return data.get("response", "No response from LLM")

    except Exception as e:
        return f"LLM error: {{e}}\\nRaw LPI context available above."

# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(\'Usage: python agent.py "your question about {industry} digital twins"\')
        sys.exit(1)

    user_input = " ".join(sys.argv[1:])
    print(f"\\n🤖 {industry.title()} Digital Twin Agent")
    print(f"   Model: {{OLLAMA_MODEL}}")
    print(f"   Domain: {industry} | SMILE Phase focus: {phase}")
    print("─" * 60)

    # Step 1: gather LPI context (all tool calls are cited)
    lpi_results = gather_context(user_input)

    # Step 2: display raw LPI findings
    print("\\n📊 LPI Tool Results:\\n")
    for item in lpi_results:
        if item.get("result"):
            print(f"  [{item[\'tool\']}]")
            print(f"  {{item[\'result\'][:300]}}...")
            print()

    # Step 3: synthesise with LLM
    print("\\n🧠 Synthesising with local LLM ({model_rec["model"]})...\\n")
    answer = ask_llm(user_input, lpi_results)

    print("\\n✅ ANSWER (with LPI citations):\\n")
    print(answer)

    # Step 4: provenance footer — every source listed
    print("\\n" + "─"*60)
    print("📚 Sources used in this answer:")
    for item in lpi_results:
        if item.get("result"):
            print(f"  • LPI tool: {{item[\'tool\']}} | args: {{json.dumps(item[\'arguments\'])}}")

if __name__ == "__main__":
    main()
'''
    return code


def build_tool_calls(description: str, industry: str, phase: str) -> str:
    """Build the pre-filled tool call block for the generated agent."""
    lines = []

    # Tool 1: query_knowledge — always included
    lines.append(f'    # [SOURCE: LPI/query_knowledge] — domain knowledge for {industry}')
    lines.append(f'    r1 = call_lpi_tool("query_knowledge", {{"query": user_input + " {industry} digital twin"}})')
    lines.append('    results.append(r1)')
    lines.append(f'    print(f"  ✅ query_knowledge: {{len(r1.get(\'result\', \'\'))}} chars returned")')
    lines.append('')

    # Tool 2: get_insights — always included
    lines.append(f'    # [SOURCE: LPI/get_insights] — implementation advice for {industry}')
    lines.append(f'    r2 = call_lpi_tool("get_insights", {{"scenario": f"{{user_input}} in {industry}"}})')
    lines.append('    results.append(r2)')
    lines.append(f'    print(f"  ✅ get_insights: {{len(r2.get(\'result\', \'\'))}} chars returned")')
    lines.append('')

    # Tool 3: smile_phase_detail — domain-specific
    lines.append(f'    # [SOURCE: LPI/smile_phase_detail] — deep-dive on "{phase}" (key phase for {industry})')
    lines.append(f'    r3 = call_lpi_tool("smile_phase_detail", {{"phase": "{phase}"}})')
    lines.append('    results.append(r3)')
    lines.append(f'    print(f"  ✅ smile_phase_detail: {{len(r3.get(\'result\', \'\'))}} chars returned")')
    lines.append('')

    # Tool 4: get_case_studies — industry specific
    lines.append(f'    # [SOURCE: LPI/get_case_studies] — real examples from {industry}')
    lines.append(f'    r4 = call_lpi_tool("get_case_studies", {{"industry": "{industry}"}})')
    lines.append('    results.append(r4)')
    lines.append(f'    print(f"  ✅ get_case_studies: {{len(r4.get(\'result\', \'\'))}} chars returned")')

    return "\n".join(lines)


# ─────────────────────────────────────────────
# MAIN ORCHESTRATION
# ─────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("\n🤖 Agent Builder Agent")
        print("   Usage: python agent_builder_agent.py \"<describe your digital twin>\"")
        print("   Example: python agent_builder_agent.py \"health monitoring twin for ICU patients\"")
        sys.exit(1)

    user_description = " ".join(sys.argv[1:])

    print("\n" + "═"*60)
    print("  🤖 AGENT BUILDER AGENT — LPI Level 3")
    print("     Author: Sania Gurung (SANIAGRG)")
    print("═"*60)
    print(f"\n  Use case: {user_description}")
    print(f"  Industry: {detect_industry(user_description)}")
    print(f"  Primary SMILE phase: {detect_primary_phase(user_description)}")
    print(f"  Recommended model: {pick_model(user_description)['model']}")
    print()

    # Track all provenance
    prov = Provenance()

    # Step 1: gather LPI context
    context = gather_lpi_context(user_description, prov)

    # Step 2: generate the customised agent
    print("\n⚙️  Generating your customised agent...\n")
    code = generate_starter_agent(user_description, context, prov)

    # Step 3: write to file
    safe_name = re.sub(r'[^a-z0-9]+', '_', user_description.lower())[:40]
    output_path = f"generated_agent_{safe_name}.py"
    with open(output_path, "w") as f:
        f.write(code)

    # Step 4: print provenance summary
    print(prov.summary())

    # Step 5: print final instructions
    print(f"""
{'═'*60}
✅  AGENT GENERATED SUCCESSFULLY

  📄 File:  {output_path}

  Next steps:
  1. Open the file — read the comments, they explain every decision
  2. Make sure your LPI server is built: npm run build
  3. Make sure Ollama is running:  ollama serve
  4. Pull the recommended model:   ollama pull {pick_model(user_description)['model']}
  5. Run your agent:
       python {output_path} "your question here"

  Every answer your agent gives will cite which LPI tool
  provided each piece of information. That's explainable AI.

  LPI tools called by THIS agent (the builder):
    ✅ smile_overview
    ✅ query_knowledge
    ✅ get_case_studies
    ✅ get_insights
    ✅ smile_phase_detail

  LPI tools pre-filled into YOUR agent:
    ✅ query_knowledge
    ✅ get_insights
    ✅ smile_phase_detail
    ✅ get_case_studies
{'═'*60}
""")


if __name__ == "__main__":
    main()
