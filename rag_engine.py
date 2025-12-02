import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
try:
    from langchain.docstore.document import Document
except ImportError:
    from langchain_core.documents import Document

from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import pandas as pd

class RAGEngine:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = None
        self.llm = None
        self._initialize_llm()
        self._initialize_vector_store()

    def _initialize_llm(self):
        model_id = "google/flan-t5-small"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512,
            temperature=0.7,
            top_p=0.95,
            repetition_penalty=1.15
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)

    def _initialize_vector_store(self):
        # Load data from CSV
        csv_path = os.path.join(os.path.dirname(__file__), 'data', 'q_a_set_Final.csv')
        
        documents = []
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                # Ensure columns exist
                if 'questions' in df.columns and 'answers' in df.columns:
                    for _, row in df.iterrows():
                        text = f"Question: {row['questions']}\nAnswer: {row['answers']}"
                        meta = {"source": "Peter Lynch QA CSV"}
                        if 'labels' in df.columns:
                            meta['label'] = row['labels']
                        documents.append(Document(page_content=text, metadata=meta))
                else:
                    print("CSV missing required columns 'questions' and 'answers'")
            except Exception as e:
                print(f"Error loading CSV: {e}")
        
        # Fallback to hardcoded if CSV fails or is empty (optional, but good for robustness)
        if not documents:
            from peter_lynch_data import peter_lynch_qa
            for item in peter_lynch_qa:
                text = f"Question: {item['question']}\nAnswer: {item['answer']}"
                documents.append(Document(page_content=text, metadata={"source": "Peter Lynch QA Default"}))
            
        self.vector_store = FAISS.from_documents(documents, self.embeddings)

    def add_stock_data_to_knowledge_base(self, df):
        # Convert dataframe rows to documents
        stock_docs = []
        for ticker, row in df.iterrows():
            # Create a summary string for the stock
            content = f"Stock: {ticker}\n"
            for col, val in row.items():
                content += f"{col}: {val}\n"
            
            stock_docs.append(Document(page_content=content, metadata={"source": "Financial Data", "ticker": ticker}))
        
        # Add to vector store
        self.vector_store.add_documents(stock_docs)

    def ask(self, query):
        if not self.vector_store:
            return "Vector Store not initialized."
            
        # Retrieve relevant documents
        docs = self.vector_store.similarity_search(query, k=3)
        context = "\n\n".join([d.page_content for d in docs])
        
        # Construct prompt
        prompt = f"Use the following context to answer the question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        
        try:
            # Invoke LLM
            # HuggingFacePipeline usually supports invoke or direct call
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            return f"Error: {str(e)}"
