import streamlit as st
from src.Prod_recommendation.llm_chains import conv_chain

def chat_with_llm(prompt: str, session_id: str):
    response = conv_chain.invoke(
        {"human_input": prompt},
        {"configurable": {"session_id": session_id}}
    )
    return response

def main():
    st.set_page_config(page_title="Retail Product Advisor", layout="centered")
    st.title("🛍️ Retail Product Advisor")

    # Step 1: Ask for user name
    if "username" not in st.session_state:
        st.session_state.username = ""

    if st.session_state.username == "":
        st.subheader("Enter your name to start")
        username = st.text_input("Your Name")
        if username:
            st.session_state.username = username
            st.success(f"Welcome, {username}! You can now enter your queries.")
            st.rerun()
        return

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    st.subheader(f"Hello {st.session_state.username}, here’s your conversation:")
    for q, r in st.session_state.chat_history:
        st.markdown(f"**You:** {q}")
        #st.markdown(f"**Advisor:** {r}")
        st.write(r)

        st.markdown("---")

    # Query box fixed at bottom
    st.subheader("Ask a new question")
    user_query = st.text_area("Enter your query:", height=100)

    if st.button("Submit Query"):
        if user_query.strip():
            with st.spinner("Analyzing your query..."):
                response = chat_with_llm(user_query, session_id=st.session_state.username)
            # Save to history
            st.session_state.chat_history.append((user_query, response))
            # Trigger rerun to refresh UI (no need to reset text area manually)
            st.rerun()
        else:
            st.warning("Please enter a query before submitting.")

if __name__ == "__main__":
    main()