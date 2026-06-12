import streamlit as st
from agent_langgraph import run_agent_ui

st.title("Insurance Policy Assistant (LangGraph)")
st.caption("Ask about policy terms or premiums — agent built with LangGraph.")

question = st.text_input("Your question:",
    placeholder="e.g. Premium for a 35-year-old, 10 lakh cover, 20 years, and the free look period?")

if st.button("Ask") and question:
    with st.spinner("Agent thinking..."):
        answer, steps = run_agent_ui(question)

    st.subheader("Answer")
    st.write(answer)

    if steps:
        st.subheader("How the agent worked")
        for s in steps:
            st.text(s)