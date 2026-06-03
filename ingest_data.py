import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

# 1. Initialize our High-Performance local vector store and embedding models
print("Initializing embedding encoder (all-MiniLM-L6-v2)...")
encoder = SentenceTransformer("all-MiniLM-L6-v2")

# We use an in-memory database configuration for lightning-fast local engineering
print("Initializing Local In-Memory Qdrant Database instance...")
qdrant_client = QdrantClient(path="qdrant_storage")

# Define our search vector dimensions (MiniLM produces 384-dimensional vectors)
COLLECTION_NAME = "intel_matrix"
qdrant_client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# 2. Document Processing & Ingestion Engine
def run_ingestion_pipeline(pdf_path):
    print(f"Parsing document structure: {pdf_path}...")
    doc = fitz.open(pdf_path)
    full_text = ""
    
    # Extract structural text metadata page by page
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        full_text += page.get_text()

    # 3. Structural Semantic Chunking Strategy
    # We maintain a 100-character overlap window so context boundary meanings are never severed
    print("Executing text partitioning into semantic chunk arrays...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        length_function=len
    )
    chunks = text_splitter.split_text(full_text)
    print(f"Generated {len(chunks)} rich text chunks from document context.")

    # 4. Vector Encoding & DB Entry Insertion
    points = []
    print("Generating dense vector spaces and injecting metadata mapping matrices...")
    for idx, chunk in enumerate(chunks):
        # Transform structural string text into a dense vector float array
        vector_embedding = encoder.encode(chunk).tolist()
        
        # Build vector payloads containing text records
        point_record = PointStruct(
            id=str(uuid.uuid4()),
            vector=vector_embedding,
            payload={"source": pdf_path, "chunk_id": idx, "content": chunk}
        )
        points.append(point_record)

    # Bulk upsert records straight into the vector core matrix
    qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
    print("Ingestion pipeline execution completed successfully!")
    return qdrant_client

# Execute the local runtime script
if __name__ == "__main__":
    client_instance = run_ingestion_pipeline("research_document.pdf")
    
    # Test a vector query directly to check if the database is operational
    test_query = "What is the primary topic discussed in the document?"
    query_vector = encoder.encode(test_query).tolist()
    
    # Modern Qdrant API standard for querying vector indices
    response = client_instance.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=2
    )
    
    print("\n--- SANITY CHECK SEARCH RESULTS FROM LOCAL VECTOR DB ---")
    for point in response.points:
        print(f"\nScore matching strength: {point.score:.4f}")
        print(f"Retrieved Metadata Chunk: {point.payload['content'][:150]}...")