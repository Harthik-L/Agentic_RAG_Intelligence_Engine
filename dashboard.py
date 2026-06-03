import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
import os

# 1. Page Configuration & Custom Styling
st.set_page_config(page_title="Agentic RAG Core", page_icon="🤖", layout="wide")
st.title("🤖 Enterprise Agentic RAG Intelligence Matrix")
st.caption("Advanced Retrieval-Augmented Generation with Self-Correcting Critic Guardrails")

# 2. System Configurations (Dynamically fetched from localized secrets mapping)
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

@st.cache_resource
def initialize_core_engines():
    """Cache models to prevent reloading on every user click"""
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    qdrant_client = QdrantClient(path="qdrant_storage")
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
    return encoder, qdrant_client, ai_client

try:
    encoder, qdrant_client, ai_client = initialize_core_engines()
    MODEL_NAME = "gemini-2.5-flash"
    COLLECTION_NAME = "intel_matrix"
except Exception as e:
    st.error("Engine Initialization Failed. Please verify your Gemini API Key configuration.")

# 3. Sidebar Document Ingestion Management
with st.sidebar:
    st.header("📥 Document Ingestion Pipeline")
    uploaded_file = st.file_uploader("Upload Target PDF Document", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("Execute Pipeline Ingestion", type="primary"):
            with st.spinner("Processing document layout and generating embeddings..."):
                # Save file locally to process temporary layout structures
                with open("temp_doc.pdf", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Extract text
                doc = fitz.open("temp_doc.pdf")
                full_text = ""
                for page in doc:
                    full_text += page.get_text()
                doc.close()  # Explicitly release file handles to drop Windows OS file locks
                
                # Split chunks
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
                chunks = text_splitter.split_text(full_text)
                
                # Index into Qdrant Vector DB with strict explicit schema mapping
                qdrant_client.recreate_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
                )
                
                # Structural payload entry formulation utilizing proper Data Models
                points = []
                for idx, chunk in enumerate(chunks):
                    vector_embedding = encoder.encode(chunk).tolist()
                    points.append(
                        PointStruct(
                            id=str(uuid.uuid4()),
                            vector=vector_embedding,
                            payload={"content": chunk}
                        )
                    )
                
                qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
                st.success(f"Successfully vectorized and indexed {len(chunks)} text blocks!")
                os.remove("temp_doc.pdf")  # Cleans up system space smoothly

# 4. Central Query Workspace Architecture
st.subheader("Interactive Query Console")
user_query = st.text_input("Enter your complex search query or empirical research question:", 
                           placeholder="e.g., What are the primary benefits of the Transformer architecture?")

if user_query:
    if st.button("Execute Agent Analysis"):
        # Create clear layout boundaries for step-by-step log files
        log_col, result_col = st.columns([1, 2])
        
        with log_col:
            st.markdown("### 📊 Agent Reasoning Logs")
            log_status = st.empty()
            log_status.info("Step 1: Calculating dense vector values...")
            
            # Vector Space Search
            query_vector = encoder.encode(user_query).tolist()
            response = qdrant_client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=4)
            
            retrieved_context = "\n".join([point.payload['content'] for point in response.points])
            log_status.success("Step 1 Complete: Vector spaces retrieved.")
            
            # Run Agentic Critic Evaluation Guardrail with Server Fault-Tolerance
            st.write("🤖 *Agent Critic evaluating context alignment...*")
            evaluation_prompt = f"""
            You are an AI Critic. Analyze if the following context contains the exact facts needed to answer this question.
            Question: {user_query}
            Context: {retrieved_context}
            Respond with exactly one word: 'YES' if the context is highly relevant, or 'NO' if it does not contain the answer.
            """
            
            try:
                critic_res = ai_client.models.generate_content(model=MODEL_NAME, contents=evaluation_prompt)
                critic_evaluation = critic_res.text.strip().upper()
                
                if "NO" in critic_evaluation:
                    st.warning("⚠️ Critic Alert: Context evaluation insufficient. Risk of hallucination flagged.")
                else:
                    st.success("✅ Critic Evaluation: Context alignment verified.")
            except Exception as e:
                st.warning("⚠️ System Note: Agent Critic API is experiencing heavy global load. Bypassing guardrail check to prevent crash...")
                critic_evaluation = "YES"  # Forces fallback to best-effort generation layer
                
        with result_col:
            st.markdown("### 🎯 Grounded Core Generation")
            with st.spinner("Compiling contextual data into verified response matrix..."):
                final_generation_prompt = f"""
                You are an expert AI Research Assistant. Answer the user's question accurately using ONLY the verified context provided below. 
                If the answer cannot be found in the context, clearly state that the document does not contain this information.
                Context: {retrieved_context}
                Question: {user_query}
                Answer:
                """
                
                # Fault-Tolerant Generation Handler
                try:
                    final_res = ai_client.models.generate_content(model=MODEL_NAME, contents=final_generation_prompt)
                    st.markdown("#### System Response:")
                    st.write(final_res.text)
                except Exception as e:
                    st.error("❌ Generation Layer Overloaded: Google's free API is under heavy global demand right now. Please wait 3 seconds and click 'Execute Agent Analysis' again to re-trigger.")
                
                with st.expander("Inspect Raw Vector Database Chunks"):
                    st.json([p.payload['content'] for p in response.points])