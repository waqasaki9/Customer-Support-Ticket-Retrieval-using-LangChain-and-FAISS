import streamlit as st
from customer_support_rag import get_chain

# Streamlit UI
st.set_page_config(page_title="Customer Support Chatbot", layout="centered")
st.title("💬 Customer Support Ticket Chatbot")
st.markdown("Ask any question based on historical support tickets.")

# 🔥 Initialize chain once only
with st.spinner("Loading model and vector index..."):
    chain = get_chain()

# Input field
query = st.text_input("🔎 Your question:")

# If there's a query, generate response
if query:
    with st.spinner("Generating response..."):
        response = chain.invoke({"input": query})
        st.markdown("### 📬 Answer:")
        st.write(response["answer"])
