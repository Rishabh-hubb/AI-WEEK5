# agent_langgraph.py - add this function
from langchain.agents import create_agent
from retrieve import retrieve

def calculate_premium(age: int, sum_assured: float, term_years: int) -> float:
    """Calculate total insurance premium over the policy term."""
    base_rate = 0.002
    age_factor = 1 + (age - 25) * 0.02 if age > 25 else 1
    return round(sum_assured * base_rate * age_factor * term_years, 2)

def search_policy(query: str) -> str:
    """Search insurance policy documents for relevant information."""
    results = retrieve(query, k=3)
    return "\n\n".join(text for text, src in results)

agent = create_agent(
    model="google_genai:gemini-3.1-flash-lite",
    tools=[calculate_premium, search_policy],
    system_prompt="You are an insurance assistant. Use search_policy for policy questions "
                  "and calculate_premium for premiums. Base answers on tool results; if not found, say so.",
)

def run_agent_ui(question):
    """Return (final_answer, steps) for the Streamlit UI."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result["messages"]

    # final answer = last message's content
    final = messages[-1].content
    if isinstance(final, list):                      # 3.x models return a list of parts
        final = " ".join(p.get("text", "") for p in final if isinstance(p, dict))

    # collect the tool-call steps from the trace
    steps = []
    for m in messages:
        if hasattr(m, "tool_calls") and m.tool_calls:
            for tc in m.tool_calls:
                steps.append(f"Called {tc['name']}({tc['args']})")
    return final, steps