# requirements.txt
# langchain==0.1.0
# openai==1.3.0
# python-dotenv==1.0.0

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Load environment variables
load_dotenv()

def create_summarizer():
    """
    Creates a text summarization chain using LangChain
    
    Architecture Decision: Using PromptTemplate for reusability
    - Templates allow us to inject variables dynamically
    - Separates prompt logic from application logic
    """
    
    # Initialize the LLM - using gpt-3.5-turbo for cost efficiency
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,  # Low temperature for consistent summaries
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Create a prompt template with clear instructions
    # Best Practice: Be specific about desired output format
    prompt = PromptTemplate(
        input_variables=["text", "max_words"],
        template="""
        Please summarize the following text in approximately {max_words} words.
        Focus on the main points and key information.
        
        Text to summarize:
        {text}
        
        Summary:
        """
    )
    
    # Create the chain - this combines the prompt and LLM
    # Design Pattern: Chain of Responsibility
    summarizer_chain = LLMChain(
        llm=llm,
        prompt=prompt,
        verbose=True  # Shows the prompt being sent to the LLM
    )
    
    return summarizer_chain

def main():
    # Sample text for testing
    sample_text = """
    Artificial Intelligence (AI) has revolutionized numerous industries over the past decade. 
    From healthcare to finance, AI applications are transforming how businesses operate and 
    deliver services. Machine learning algorithms can now diagnose diseases with remarkable 
    accuracy, predict market trends, and automate complex decision-making processes. 
    However, the rapid advancement of AI also raises important ethical considerations, 
    including job displacement, privacy concerns, and the need for transparent algorithms. 
    As we move forward, it's crucial to balance innovation with responsible AI development 
    to ensure these technologies benefit society as a whole.
    """
    
    # Create the summarizer
    summarizer = create_summarizer()
    
    # Use the chain to summarize text
    # Performance Consideration: Each invoke call makes an API request
    result = summarizer.invoke({
        "text": sample_text,
        "max_words": 50
    })
    
    print("Original Text Length:", len(sample_text.split()))
    print("\nSummary:")
    print(result['text'])

if __name__ == "__main__":
    main()
