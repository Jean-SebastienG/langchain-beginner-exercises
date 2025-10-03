from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

class SmartChatbot:
    def __init__(self, memory_window=5):
        """
        Initialize chatbot with memory capabilities
        
        Architecture Decision: Using ConversationBufferWindowMemory
        - Keeps only the last N exchanges to manage token limits
        - Prevents context from growing too large
        - Maintains recent conversation context
        """
        
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,  # Slightly higher for more conversational responses
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Memory Management Strategy:
        # ConversationBufferWindowMemory keeps only recent messages
        # This prevents token limit issues while maintaining context
        self.memory = ConversationBufferWindowMemory(
            k=memory_window,  # Keep last 5 exchanges
            return_messages=True  # Return as message objects
        )
        
        # Custom prompt for better personality
        # Best Practice: Define clear role and behavior expectations
        self.prompt = PromptTemplate(
            input_variables=["history", "input"],
            template="""
            You are a helpful and knowledgeable assistant. You maintain context 
            from our conversation and provide thoughtful, detailed responses.
            
            Conversation History:
            {history}
            
            Human: {input}
            Assistant: """
        )
        
        # Create the conversation chain
        # Design Pattern: Decorator pattern (memory decorates the basic chain)
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=self.prompt,
            verbose=True
        )
    
    def chat(self, user_input):
        """
        Process user input and return response
        
        Error Handling: Wraps API calls to handle potential failures
        """
        try:
            response = self.conversation.predict(input=user_input)
            return response
        except Exception as e:
            return f"Sorry, I encountered an error: {str(e)}"
    
    def get_memory_summary(self):
        """
        Utility method to inspect current memory state
        Useful for debugging and understanding memory behavior
        """
        return self.memory.buffer

def main():
    print("🤖 Smart Chatbot with Memory")
    print("Type 'quit' to exit, 'memory' to see conversation history\n")
    
    # Initialize chatbot
    chatbot = SmartChatbot(memory_window=3)
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye! 👋")
            break
        elif user_input.lower() == 'memory':
            print("\n--- Conversation Memory ---")
            print(chatbot.get_memory_summary())
            print("--- End Memory ---\n")
            continue
        elif not user_input:
            continue
        
        # Get response from chatbot
        response = chatbot.chat(user_input)
        print(f"Bot: {response}\n")

if __name__ == "__main__":
    main()
