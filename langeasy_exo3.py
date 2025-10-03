import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.document_loaders import TextFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

class DocumentQA:
    def __init__(self, document_path):
        """
        Initialize Document Q&A system with RAG architecture
        
        RAG Architecture Explanation:
        1. Retrieval: Find relevant document chunks
        2. Augmentation: Add retrieved context to prompt
        3. Generation: LLM generates answer using context
        
        This approach allows the LLM to answer questions about
        specific documents it wasn't trained on.
        """
        
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,  # Deterministic for factual Q&A
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Load and process documents
        self.vectorstore = self._create_vectorstore(document_path)
        
        # Create custom prompt for better context usage
        # Best Practice: Explicitly instruct the model how to use context
        self.qa_prompt = PromptTemplate(
            template="""
            Use the following context to answer the question. If you cannot find 
            the answer in the context, say "I don't have enough information to answer that question."
            
            Context:
            {context}
            
            Question: {question}
            
            Answer: """,
            input_variables=["context", "question"]
        )
        
        # Create the QA chain
        # Design Pattern: Strategy pattern (different retrieval strategies possible)
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # Stuff all retrieved docs into prompt
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
            ),
            chain_type_kwargs={"prompt": self.qa_prompt},
            return_source_documents=True  # Include source for transparency
        )
    
    def _create_vectorstore(self, document_path):
        """
        Create vector store from document
        
        Text Splitting Strategy:
        - RecursiveCharacterTextSplitter tries to split on sentences first
        - Maintains semantic coherence better than fixed-size chunks
        - Overlap ensures important information isn't lost at boundaries
        """
        
        # Load document
        loader = TextFileLoader(document_path)
        documents = loader.load()
        
        # Split text into chunks
        # Performance Consideration: Chunk size affects retrieval quality
        # Too small: May lose context
        # Too large: May include irrelevant information
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Characters per chunk
            chunk_overlap=200,  # Overlap to maintain context
            separators=["\n\n", "\n", ". ", " ", ""]  # Split hierarchy
        )
        
        texts = text_splitter.split_documents(documents)
        
        # Create embeddings
        # Embeddings convert text to numerical vectors for similarity search
        embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Create vector store
        # FAISS: Facebook AI Similarity Search - efficient vector database
        vectorstore = FAISS.from_documents(texts, embeddings)
        
        print(f"Created vector store with {len(texts)} document chunks")
        return vectorstore
    
    def ask_question(self, question):
        """
        Ask a question about the document
        
        Returns both answer and source documents for transparency
        """
        try:
            result = self.qa_chain({"query": question})
            
            return {
                "answer": result["result"],
                "sources": result["source_documents"]
            }
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "sources": []
            }
    
    def similarity_search(self, query, k=3):
        """
        Utility method to see what documents are being retrieved
        Useful for debugging retrieval quality
        """
        docs = self.vectorstore.similarity_search(query, k=k)
        return docs

def create_sample_document():
    """Create a sample document for testing"""
    sample_content = """
    Machine Learning Fundamentals
    
    Machine learning is a subset of artificial intelligence that enables computers 
    to learn and improve from experience without being explicitly programmed. 
    
    Types of Machine Learning:
    
    1. Supervised Learning: Uses labeled training data to learn a mapping from 
    inputs to outputs. Examples include classification and regression tasks.
    
    2. Unsupervised Learning: Finds hidden patterns in data without labeled examples. 
    Common techniques include clustering and dimensionality reduction.
    
    3. Reinforcement Learning: An agent learns to make decisions by taking actions 
    in an environment and receiving rewards or penalties.
    
    Popular Algorithms:
    - Linear Regression: Predicts continuous values
    - Decision Trees: Creates a tree-like model of decisions
    - Neural Networks: Inspired by biological neural networks
    - Support Vector Machines: Finds optimal boundaries between classes
    
    Applications:
    Machine learning is used in recommendation systems, image recognition, 
    natural language processing, autonomous vehicles, and medical diagnosis.
    """
    
    with open("ml_guide.txt", "w") as f:
        f.write(sample_content)
    
    return "ml_guide.txt"

def main():
    print("📚 Document Q&A System with RAG")
    print("Creating sample document...")
    
    # Create sample document
    doc_path = create_sample_document()
    
    # Initialize Q&A system
    print("Initializing Q&A system...")
    qa_system = DocumentQA(doc_path)
    
    # Sample questions
    questions = [
        "What are the three types of machine learning?",
        "What is supervised learning?",
        "What are some applications of machine learning?",
        "How do neural networks work?",  # This should say insufficient info
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        result = qa_system.ask_question(question)
        print(f"🤖 Answer: {result['answer']}")
        
        # Show source documents for transparency
        if result['sources']:
            print(f"📄 Sources: {len(result['sources'])} document chunks used")
    
    # Interactive mode
    print("\n" + "="*50)
    print("Interactive mode - ask your own questions!")
    print("Type 'quit' to exit")
    
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() == 'quit':
            break
        
        result = qa_system.ask_question(question)
        print(f"Answer: {result['answer']}")

if __name__ == "__main__":
    main()
