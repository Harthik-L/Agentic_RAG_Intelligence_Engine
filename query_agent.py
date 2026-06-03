from google import genai
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# 1. Configure the modern client architecture (Paste your API Key here)
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY_HERE"
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"  # Utilizing the flagship high-performance flash model

# 2. Re-connect to our persistent vector store and local encoder
encoder = SentenceTransformer("all-MiniLM-L6-v2")
qdrant_client = QdrantClient(path="qdrant_storage")
COLLECTION_NAME = "intel_matrix"

def agent_intelligence_loop(user_query):
    print(f"\n[Agent Logic] STEP 1: Encoding query and searching vector space...")
    query_vector = encoder.encode(user_query).tolist()
    
    # Modern Qdrant API standard for querying vector indices from disk
    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=3
    )
    
    # Consolidate retrieved contexts
    retrieved_context = ""
    for point in response.points:
        retrieved_context += point.payload['content'] + "\n"

    # --- AGENTIC GUARDRAIL (Self-Correction Critic Step) ---
    print("[Agent Logic] STEP 2: Analyzing if retrieved context is sufficient...")
    evaluation_prompt = f"""
    You are an AI Critic. Analyze if the following context contains the exact facts needed to answer this question.
    Question: {user_query}
    Context: {retrieved_context}
    
    Respond with exactly one word: 'YES' if the context is highly relevant, or 'NO' if it does not contain the answer.
    """
    
    critic_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=evaluation_prompt
    )
    critic_evaluation = critic_response.text.strip().upper()
    
    if "NO" in critic_evaluation:
        print("⚠️ [Agent Alert] Warning: High risk of hallucination! Retrieved context looks insufficient. Attempting best-effort response anyway...")
    else:
        print("✅ [Agent Evaluation] Context validated. Generating grounded response...")

    # --- FINAL REASONING GENERATION ---
    final_generation_prompt = f"""
    You are an expert AI Research Assistant. Answer the user's question accurately using ONLY the verified context provided below. 
    If the answer cannot be found in the context, clearly state that the document does not contain this information.
    
    Context:
    {retrieved_context}
    
    Question: {user_query}
    Answer:
    """
    
    final_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=final_generation_prompt
    )
    return final_response.text

if __name__ == "__main__":
    # Test your engine with a specific question about the Transformer paper
    query = "What are the primary benefits of the Transformer architecture compared to recurrent networks?"
    
    answer = agent_intelligence_loop(query)
    print("\n--- FINAL AGENT ANSWER ---")
    print(answer)