from rag_engine import RAGEngine

print("Initializing RAG Engine...")
rag = RAGEngine()
print("RAG Engine Initialized.")

query = "How does Peter Lynch categorize stocks?"
print(f"\nQuery: {query}")

print("Asking...")
response = rag.ask(query)
print(f"Response: {response}")
