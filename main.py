import json
import inspect
from typing import Callable, Dict, List, Any, Optional
from groq import Groq

# ==========================================
# 1. TOOLS COMPONENT (Registry & Definitions)
# ==========================================
class ToolRegistry:
    """Manages custom tools that the agent can discover and execute."""
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.schemas: List[Dict[str, Any]] = []

    def register(self, name: str, description: str, parameters: dict):
        """Decorator to register a custom python function as a tool."""
        def decorator(func: Callable):
            self.tools[name] = func
            self.schemas.append({
                "name": name,
                "description": description,
                "parameters": parameters
            })
            return func
        return decorator

    def execute(self, name: str, arguments: dict) -> Any:
        if name not in self.tools:
            return f"Error: Tool '{name}' not found."
        try:
            return self.tools[name](**arguments)
        except Exception as e:
            return f"Error executing tool '{name}': {str(e)}"

# Initialize your registry
my_tools = ToolRegistry()

# 1. Addition Tool
@my_tools.register(
    name="add",
    description="Adds two numbers together.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The first number."},
            "b": {"type": "number", "description": "The second number."}
        },
        "required": ["a", "b"]
    }
)
def add(a: float, b: float) -> float:
    return a + b


# 2. Subtraction Tool
@my_tools.register(
    name="subtract",
    description="Subtracts the second number from the first number.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The number to subtract from."},
            "b": {"type": "number", "description": "The number to subtract."}
        },
        "required": ["a", "b"]
    }
)
def subtract(a: float, b: float) -> float:
    return a - b


# 3. Multiplication Tool
@my_tools.register(
    name="multiply",
    description="Multiplies two numbers together.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The first number."},
            "b": {"type": "number", "description": "The second number."}
        },
        "required": ["a", "b"]
    }
)
def multiply(a: float, b: float) -> float:
    return a * b


# 4. Division Tool
@my_tools.register(
    name="divide",
    description="Divides the first number by the second number.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "The numerator."},
            "b": {"type": "number", "description": "The denominator."}
        },
        "required": ["a", "b"]
    }
)
def divide(a: float, b: float) -> str | float:
    if b == 0:
        return "Error: Division by zero is not allowed."
    return a / b


# ==========================================
# 2. MEMORY & STATE COMPONENT
# ==========================================
class AgentState:
    """Tracks context, conversation history, and intermediate steps."""
    def __init__(self, system_prompt: str):
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self.scratchpad: List[Dict[str, Any]] = []

    def add_message(self, role: str, content: str, tool_call_id: str = None, name: str = None):
        msg = {"role": role, "content": content}
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        if name:
            msg["name"] = name
        self.messages.append(msg)

    def log_step(self, step_data: dict):
        self.scratchpad.append(step_data)


# ==========================================
# 3. LLM CLIENT COMPONENT (Interface)
# ==========================================
class LLMClient:
    """Handles communication with the Language Model provider via Groq."""
    def __init__(self, api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model_name = model_name
        self.client = Groq(api_key=self.api_key if self.api_key else None)

    def generate(self, messages: list, tools: list = None) -> dict:
        formatted_tools = [{"type": "function", "function": t} for t in tools] if tools else None

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=formatted_tools,
            tool_choice="auto" if formatted_tools else None
        )

        response_message = response.choices[0].message
        content = response_message.content or ""
        
        tool_calls_parsed = []
        if response_message.tool_calls:
            for tc in response_message.tool_calls:
                tool_calls_parsed.append({
                    "id": tc.id,  # Captured the unique tool call id here
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments)
                })

        return {
            "content": content,
            "tool_calls": tool_calls_parsed,
            "raw_message": response_message  # Keep raw message object to append assistant messages with tool calls natively
        }


# ==========================================
# 4. CONTROL LOOP COMPONENT (The Agent Core)
# ==========================================
class AgentLoop:
    """Governs the Observe -> Think -> Act cycle."""
    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_iterations: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_iterations = max_iterations

    def run(self, goal: str, state: AgentState) -> str:
        state.add_message("user", goal)
        print(f"\n[AGENT START] New Goal Received: {goal}")
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            print(f"\n--- Iteration {iteration} ---")
            
            response = self.llm.generate(
                messages=state.messages, 
                tools=self.tools.schemas
            )
            
            ai_content = response.get("content", "")
            tool_calls = response.get("tool_calls", [])
            raw_message = response.get("raw_message")

            if ai_content:
                print(f"[THINKING]: {ai_content}")

            if raw_message and raw_message.tool_calls:
                state.messages.append(raw_message)
            elif ai_content:
                state.add_message("assistant", ai_content)

            if not tool_calls:
                print(f"[AGENT FINISHED]: {ai_content}")
                return ai_content

            for call in tool_calls:
                tool_id = call["id"]
                tool_name = call["name"]
                tool_args = call["arguments"]
                
                print(f"[ACT]: Agent decided to call tool '{tool_name}' with arguments {tool_args}")
                state.log_step({"iteration": iteration, "tool": tool_name, "args": tool_args})
                
                tool_result = self.tools.execute(tool_name, tool_args)
                print(f"[OBSERVE]: Tool output -> {tool_result}")
                
                state.add_message(
                    role="tool", 
                    content=str(tool_result), 
                    tool_call_id=tool_id,
                    name=tool_name
                )

        return "Agent reached maximum iterations without completing the goal."
# ==========================================
# 5. ASSEMBLY & CUSTOMIZATION (Your Math Agent)
# ==========================================
# Note: When imported into app.py, this block is skipped, 
# allowing Streamlit to initialize the agent and handle user input.
if __name__ == "__main__":
    print("This is the backend module for your Math Agent.")
