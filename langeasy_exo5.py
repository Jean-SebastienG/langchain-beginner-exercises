import os
import json
from typing import List, Dict, Any
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.document_loaders import TextFileLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

load_dotenv()

class AdvancedDocumentRAG:
    def __init__(self, documents_config: List[Dict[str, Any]]):
        """
        Initialize advanced RAG system with multiple documents and metadata
        
        Advanced RAG Features:
        1. Multiple document types (PDF, TXT)
        2. Metadata filtering (by category, date, etc.)
        3. Query routing (different strategies for different query types)
        4. Source attribution and confidence scoring
        
        documents_config format:
        [
            {
                "path": "path/to/doc.pdf",
                "category": "technical",
                "date": "2024-01-01",
                "author": "John Doe"
            }
        ]
        """
        
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.1,  # Slightly creative for better explanations
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Process documents and create vector store
        self.vectorstore = self._create_advanced_vectorstore(documents_config)
        
        # Create specialized prompts for different query types
        self.prompts = self._create_specialized_prompts()
        
        # Create multiple QA chains for different scenarios
        self.qa_chains = self._create_qa_chains()
    
    def _create_advanced_vectorstore(self, documents_config: List[Dict[str, Any]]):
        """
        Create vector store with rich metadata
        
        Metadata Strategy:
        - Each document chunk includes source metadata
        - Enables filtering by category, date, author, etc.
        - Supports advanced search strategies
        """
        all_documents = []
        
        for doc_config in documents_config:
            try:
                # Load document based on file type
                file_path = doc_config["path"]
                
                if file_path.endswith('.pdf'):
                    loader = PyPDFLoader(file_path)
                else:
                    loader = TextFileLoader(file_path)
                
                documents = loader.load()
                
                # Add metadata to each document
                for doc in documents:
                    doc.metadata.update({
                        "category": doc_config.get("category", "general"),
                        "date": doc_config.get("date", "unknown"),
                        "author": doc_config.get("author", "unknown"),
                        "source_file": file_path
                    })
                
                all_documents.extend(documents)
                print(f"✅ Loaded {len(documents)} pages from {file_path}")
                
            except Exception as e:
                print(f"❌ Error loading {doc_config['path']}: {str(e)}")
        
        if not all_documents:
            raise ValueError("No documents were successfully loaded")
        
        # Advanced text splitting with metadata preservation
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Smaller chunks for better precision
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
        
        # Split documents while preserving metadata
        split_documents = text_splitter.split_documents(all_documents)
        
        # Create vector store with metadata
        vectorstore = FAISS.from_documents(split_documents, self.embeddings)
        
        print(f"📚 Created vector store with {len(split_documents)} document chunks")
        return vectorstore
    
    def _create_specialized_prompts(self) -> Dict[str, PromptTemplate]:
        """
        Create different prompts for different types of queries
        
        Prompt Engineering Strategy:
        - Factual queries: Emphasize accuracy and source citation
        - Analytical queries: Encourage synthesis and reasoning
        - Comparison queries: Focus on highlighting differences
        """
        
        prompts = {
            "factual": PromptTemplate(
                template="""
                You are a precise research assistant. Use the provided context to answer 
                the question with factual accuracy. Always cite your sources.
                
                Context:
                {context}
                
                Question: {question}
                
                Instructions:
                1. Answer based only on the provided context
                2. If information is not in the context, say so clearly
                3. Cite the source document for each fact
                4. Be concise and precise
                
                Answer:""",
                input_variables=["context", "question"]
            ),
            
            "analytical": PromptTemplate(
                template="""
                You are an analytical research assistant. Use the provided context to 
                provide a thoughtful analysis of the question.
                
                Context:
                {context}
                
                Question: {question}
                
                Instructions:
                1. Synthesize information from multiple sources if available
                2. Provide reasoning for your analysis
                3. Highlight any limitations in the available information
                4. Structure your response clearly
                
                Analysis:""",
                input_variables=["context", "question"]
            ),
            
            "comparison": PromptTemplate(
                template="""
                You are a comparative analysis assistant. Use the provided context to 
                compare and contrast different concepts, approaches, or ideas.
                
                Context:
                {context}
                
                Question: {question}
                
                Instructions:
                1. Identify key similarities and differences
                2. Use structured comparison (pros/cons, tables, etc.)
                3. Base comparisons only on provided context
                4. Highlight any gaps in comparative information
                
                Comparison:""",
                input_variables=["context", "question"]
            )
        }
        
        return prompts
    
    def _create_qa_chains(self) -> Dict[str, RetrievalQA]:
        """
        Create specialized QA chains for different query types
        
        Chain Strategy Pattern:
        Different chains optimized for different types of questions
        """
        chains = {}
        
        for prompt_type, prompt in self.prompts.items():
            chains[prompt_type] = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(
                    search_kwargs={"k": 4}  # Retrieve more docs for complex queries
                ),
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True
            )
        
        return chains
    
    def _classify_query(self, question: str) -> str:
        """
        Classify query type to choose appropriate prompt
        
        Query Classification Strategy:
        - Simple keyword-based classification
        - In production, could use a separate classifier model
        """
        question_lower = question.lower()
        
        comparison_keywords = ["compare", "difference", "versus", "vs", "contrast", "better", "worse"]
        analytical_keywords = ["analyze", "why", "how", "explain", "discuss", "evaluate"]
        
        if any(keyword in question_lower for keyword in comparison_keywords):
            return "comparison"
        elif any(keyword in question_lower for keyword in analytical_keywords):
            return "analytical"
        else:
            return "factual"
    
    def search_with_filters(self, query: str, filters: Dict[str, str] = None) -> List[Document]:
        """
        Search documents with metadata filters
        
        Advanced Search Features:
        - Filter by category, author, date, etc.
        - Combine semantic search with metadata filtering
        """
        # This is a simplified version - FAISS doesn't support metadata filtering directly
        # In production, use Pinecone, Weaviate, or Chroma for advanced filtering
        
        all_docs = self.vectorstore.similarity_search(query, k=10)
        
        if not filters:
            return all_docs[:4]
        
        # Manual filtering (in production, use database-level filtering)
        filtered_docs = []
        for doc in all_docs:
            match = True
            for key, value in filters.items():
                if doc.metadata.get(key) != value:
                    match = False
                    break
            if match:
                filtered_docs.append(doc)
        
        return filtered_docs[:4]
    
    def ask_question(self, question: str, filters: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Ask a question with optional metadata filtering
        
        Advanced Query Processing:
        1. Classify query type
        2. Apply metadata filters if specified
        3. Use appropriate QA chain
        4. Return structured response with metadata
        """
        try:
            # Classify query to choose appropriate chain
            query_type = self._classify_query(question)
            
            # Get relevant documents with filtering
            if filters:
                relevant_docs = self.search_with_filters(question, filters)
                # Create a temporary retriever with filtered docs
                # This is simplified - in production, use proper filtered retrieval
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # Use the appropriate prompt directly
                prompt = self.prompts[query_type]
                formatted_prompt = prompt.format(context=context, question=question)
                response = self.llm.invoke(formatted_prompt)
                
                result = {
                    "answer": response.content,
                    "query_type": query_type,
                    "sources": relevant_docs,
                    "filters_applied": filters
                }
            else:
                # Use the appropriate QA chain
                chain = self.qa_chains[query_type]
                result_raw = chain({"query": question})
                
                result = {
                    "answer": result_raw["result"],
                    "query_type": query_type,
                    "sources": result_raw["source_documents"],
                    "filters_applied": None
                }
            
            return result
            
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "query_type": "error",
                "sources": [],
                "filters_applied": filters
            }
    
    def get_document_summary(self) -> Dict[str, Any]:
        """
        Get summary of loaded documents and their metadata
        """
        # This would require storing document metadata separately
        # Simplified version for demonstration
        return {
            "total_chunks": self.vectorstore.index.ntotal,
            "available_filters": ["category", "author", "date", "source_file"]
        }

def create_sample_documents():
    """
    Create sample documents with different categories for testing
    """
    
    # Technical document
    tech_content = """
    Software Architecture Patterns
    
    Microservices Architecture:
    Microservices architecture is a design approach where applications are built 
    as a collection of loosely coupled services. Each service is independently 
    deployable and scalable.
    
    Benefits:
    - Independent deployment and scaling
    - Technology diversity
    - Fault isolation
    - Team autonomy
    
    Challenges:
    - Distributed system complexity
    - Network latency
    - Data consistency
    - Monitoring and debugging
    
    Monolithic Architecture:
    A monolithic architecture is a traditional approach where the entire application 
    is deployed as a single unit.
    
    Benefits:
    - Simpler development and testing
    - Easier deployment
    - Better performance for small applications
    
    Challenges:
    - Scaling limitations
    - Technology lock-in
    - Large codebase complexity
    """
    
    # Business document
    business_content = """
    Digital Transformation Strategy
    
    Digital transformation is the integration of digital technology into all areas 
    of a business, fundamentally changing how you operate and deliver value to customers.
    
    Key Components:
    1. Customer Experience: Improving customer interactions through digital channels
    2. Operational Processes: Automating and optimizing business processes
    3. Business Models: Creating new revenue streams through digital products
    
    Implementation Steps:
    1. Assess current digital maturity
    2. Define digital vision and strategy
    3. Identify key transformation areas
    4. Develop implementation roadmap
    5. Execute and measure progress
    
    Success Factors:
    - Leadership commitment
    - Cultural change management
    - Employee training and development
    - Technology infrastructure
    - Data-driven decision making
    """
    
    # Create files
    with open("tech_architecture.txt", "w") as f:
        f.write(tech_content)
    
    with open("business_strategy.txt", "w") as f:
        f.write(business_content)
    
    # Return document configuration
    return [
        {
            "path": "tech_architecture.txt",
            "category": "technical",
            "date": "2024-01-15",
            "author": "Tech Team"
        },
        {
            "path": "business_strategy.txt",
            "category": "business",
            "date": "2024-01-20",
            "author": "Strategy Team"
        }
    ]

def main():
    print("🚀 Advanced RAG System with Metadata Filtering")
    print("="*60)
    
    # Create sample documents
    print("Creating sample documents...")
    documents_config = create_sample_documents()
    
    # Initialize advanced RAG system
    print("Initializing advanced RAG system...")
    rag_system = AdvancedDocumentRAG(documents_config)
    
    # Get system summary
    summary = rag_system.get_document_summary()
    print(f"System ready! {summary['total_chunks']} document chunks loaded")
    
    # Example queries with different types and filters
    example_queries = [
        {
            "question": "What are the benefits of microservices architecture?",
            "filters": {"category": "technical"},
            "description": "Factual query with technical filter"
        },
        {
            "question": "Compare microservices and monolithic architectures",
            "filters": None,
            "description": "Comparison query without filters"
        },
        {
            "question": "Why is digital transformation important for businesses?",
            "filters": {"category": "business"},
            "description": "Analytical query with business filter"
        },
        {
            "question": "What are the key success factors mentioned in the documents?",
            "filters": None,
            "description": "Cross-document factual query"
        }
    ]
    
    print("\nExample queries:")
    for i, example in enumerate(example_queries, 1):
        print(f"\n{i}. {example['description']}")
        print(f"   Question: {example['question']}")
        if example['filters']:
            print(f"   Filters: {example['filters']}")
        
        result = rag_system.ask_question(example['question'], example['filters'])
        
        print(f"   Query Type: {result['query_type']}")
        print(f"   Answer: {result['answer'][:200]}...")
        print(f"   Sources: {len(result['sources'])} documents")
        print("-" * 50)
    
    # Interactive mode
    print("\nInteractive mode!")
    print("Available filters: category (technical/business), author, date")
    print("Query types: factual, analytical, comparison (auto-detected)")
    print("Type 'quit' to exit\n")
    
    while True:
        question = input("Your question: ").strip()
        if question.lower() == 'quit':
            break
        
        # Ask for filters
        filter_input = input("Filters (e.g., category:technical) or press Enter: ").strip()
        filters = None
        if filter_input:
            try:
                key, value = filter_input.split(":")
                filters = {key.strip(): value.strip()}
            except:
                print("Invalid filter format. Using no filters.")
        
        if question:
            result = rag_system.ask_question(question, filters)
            print(f"\nQuery Type: {result['query_type']}")
            print(f"Answer: {result['answer']}")
            print(f"Sources: {len(result['sources'])} documents used")
            if result['filters_applied']:
                print(f"Filters: {result['filters_applied']}")
            print()

if __name__ == "__main__":
    main()
