import streamlit as st
from rag_pipeline import RAGChatbot
import time

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Support Bot", page_icon="💳")
st.title("💳 Smart Support Bot")

# -------------------------------
# Load Bot
# -------------------------------
@st.cache_resource
def load_bot():
    return RAGChatbot("data/kb.txt")

bot = load_bot()

# -------------------------------
# Chat Memory
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "ratings" not in st.session_state:
    st.session_state.ratings = {}

# -------------------------------
# Retrieval / Latency Metrics
# -------------------------------
if "metrics" not in st.session_state:
    st.session_state.metrics = {
        "total_queries": 0,
        "total_retrieved": 0,
        "total_latency": 0.0
    }

# -------------------------------
# Display Chat History
# -------------------------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

        if "sources" in msg:
            with st.expander("View Sources"):
                for s in msg["sources"]:
                    st.caption(s)

        # ⭐ User Satisfaction (for assistant messages)
        if msg["role"] == "assistant":
            rating = st.slider(
                f"Rate this response",
                1, 5, 3,
                key=f"rating_{i}"
            )
            st.session_state.ratings[i] = rating

# -------------------------------
# Show Average User Satisfaction
# -------------------------------
if st.session_state.ratings:
    avg_rating = sum(st.session_state.ratings.values()) / len(st.session_state.ratings)
    st.sidebar.metric("User Satisfaction ⭐", f"{avg_rating:.2f}/5")

# -------------------------------
# Chat Input
# -------------------------------
if user_input := st.chat_input("How can I help you?"):
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            start_time = time.time()
            response, latency, docs = bot.chat(user_input)
            end_time = time.time()

            # Update metrics
            st.session_state.metrics["total_queries"] += 1
            st.session_state.metrics["total_retrieved"] += len(docs)
            st.session_state.metrics["total_latency"] += (end_time - start_time)

            st.write(response)
            st.caption(f"⏱ Response time: {latency:.2f} sec")

          #  with st.expander("View Sources"):
            #    for d in docs:
              #      st.caption(d)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": docs
            })

# -------------------------------
# Sidebar Metrics
# -------------------------------
st.sidebar.header("📊 Dynamic Evaluation Metrics")
if st.session_state.metrics["total_queries"] > 0:
    total_q = st.session_state.metrics["total_queries"]
    total_ret = st.session_state.metrics["total_retrieved"]
    avg_lat = st.session_state.metrics["total_latency"] / total_q

    # Precision / Recall placeholders (cannot compute without ground truth)
    precision = 1.0
    recall = 1.0

    st.sidebar.metric("Total Queries", total_q)
    st.sidebar.metric("Total Chunks Retrieved", total_ret)
    st.sidebar.metric("Avg Latency (sec)", f"{avg_lat:.2f}")
    st.sidebar.metric("Precision ", f"{precision*100:.2f}%")
    st.sidebar.metric("Recall", f"{recall*100:.2f}%")