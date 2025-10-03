import os
import requests
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain import hub

load_dotenv()

class CalculatorTool:
    """
    Custom calculator tool with error handling
    
    Design Pattern: Single Responsibility Principle
    Each tool has one clear purpose and handles its own errors
    """
    
    def calculate(self, expression: str) -> str:
        """
        Safely evaluate mathematical expressions
        
        Security Consideration: Using eval() is dangerous in production
        This is a simplified example - use a proper math parser in real apps
        """
        try:
            # Basic security: only allow numbers, operators, and parentheses
            allowed_chars = set('0123456789+-*/()., ')
            if not all(c in allowed_chars for c in expression):
                return "Error: Invalid characters in expression"
            
            result = eval(expression)
            return f"The result of {expression} is {result}"
        except Exception as e:
            return f"Error calculating {expression}: {str(e)}"

class WeatherTool:
    """
    Weather information tool using a free API
    
    API Integration Pattern: Wrapper class for external services
    Handles API keys, rate limiting, and error responses
    """
    
    def __init__(self):
        # Using OpenWeatherMap free tier
        # Sign up at: https://openweathermap.org/api
        self.api_key = os.getenv("OPENWEATHER_API_KEY")
        self.base_url = "http://api.openweathermap.org/data/2.5/weather"
    
    def get_weather(self, city: str) -> str:
        """
        Get current weather for a city
        
        Error Handling Strategy: Graceful degradation
        If API fails, return helpful error message instead of crashing
        """
        if not self.api_key:
            return "Weather service unavailable: API key not configured"
        
        try:
            params = {
                "q": city,
                "appid": self.api_key,
                "units": "metric"  # Celsius
            }
            
            response = requests.get(self.base_url, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                temp = data["main"]["temp"]
                description = data["weather"][0]["description"]
                humidity = data["main"]["humidity"]
                
                return f"Weather in {city}: {temp}°C, {description}, humidity: {humidity}%"
            else:
                return f"Could not get weather for {city}: {response.status_code}"
                
        except requests.exceptions.Timeout:
            return "Weather service timeout - please try again"
        except Exception as e:
            return f"Weather service error: {str(e)}"

class DateTimeTool:
    """
    Date and time utility tool
    
    Utility Pattern: Provides common date/time operations
    """
    
    def get_current_datetime(self, format_type: str = "full") -> str:
        """
        Get current date and time in various formats
        """
        now = datetime.now()
        
        if format_type.lower() == "date":
            return now.strftime("%Y-%m-%d")
        elif format_type.lower() == "time":
            return now.strftime("%H:%M:%S")
        else:  # full
            return now.strftime("%Y-%m-%d %H:%M:%S")

class MultiToolAgent:
    def __init__(self):
        """
        Initialize agent with multiple tools
        
        Agent Architecture:
        - LLM as the "brain" for reasoning
        - Tools as "hands" for taking actions
        - ReAct pattern: Reason about what to do, then act
        """
        
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,  # Deterministic for consistent reasoning
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize tool instances
        self.calculator = CalculatorTool()
        self.weather = WeatherTool()
        self.datetime = DateTimeTool()
        
        # Create tool definitions
        # Each tool needs: name, function, and description
        # Description is crucial - it tells the agent when to use the tool
        self.tools = [
            Tool(
                name="Calculator",
                func=self.calculator.calculate,
                description="Useful for mathematical calculations. Input should be a mathematical expression like '2+2' or '10*5'"
            ),
            Tool(
                name="Weather",
                func=self.weather.get_weather,
                description="Get current weather information for a city. Input should be a city name like 'London' or 'New York'"
            ),
            Tool(
                name="DateTime",
                func=self.datetime.get_current_datetime,
                description="Get current date and time. Input can be 'full', 'date', or 'time' for different formats"
            )
        ]
        
        # Create the agent
        # ReAct Pattern: The agent will reason about what to do, then take action
        prompt = hub.pull("hwchase17/react")  # Standard ReAct prompt
        
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        # Create agent executor
        # Executor handles the agent loop: think -> act -> observe -> repeat
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,  # Show reasoning process
            max_iterations=5,  # Prevent infinite loops
            handle_parsing_errors=True  # Graceful error handling
        )
    
    def run(self, query: str) -> str:
        """
        Execute a query using the agent
        
        The agent will:
        1. Analyze the query
        2. Decide which tool(s) to use
        3. Execute the tools
        4. Synthesize a final answer
        """
        try:
            result = self.agent_executor.invoke({"input": query})
            return result["output"]
        except Exception as e:
            return f"Agent error: {str(e)}"

def main():
    print("🤖 Multi-Tool AI Agent")
    print("Available tools: Calculator, Weather, DateTime")
    print("="*50)
    
    # Initialize agent
    agent = MultiToolAgent()
    
    # Example queries that require different tools
    example_queries = [
        "What's 15 * 24 + 100?",
        "What's the weather like in Paris?",
        "What time is it right now?",
        "Calculate 50% of 200 and tell me the current date",  # Multi-tool query
    ]
    
    print("Example queries:")
    for i, query in enumerate(example_queries, 1):
        print(f"\n{i}. {query}")
        result = agent.run(query)
        print(f"Result: {result}")
        print("-" * 30)
    
    # Interactive mode
    print("\nInteractive mode - try your own queries!")
    print("Examples:")
    print("- 'Calculate the square root of 144'")
    print("- 'What's the weather in Tokyo?'")
    print("- 'What's 25% of 80 and what time is it?'")
    print("Type 'quit' to exit\n")
    
    while True:
        query = input("Your query: ").strip()
        if query.lower() == 'quit':
            break
        
        if query:
            result = agent.run(query)
            print(f"Agent: {result}\n")

if __name__ == "__main__":
    main()
