import os
import tempfile

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType
from langchain_experimental.tools import PythonREPLTool

# Load env variables (for GROQ key)
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def _create_llm():
    """Return a configured Groq LLM instance."""
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
    )


def _build_column_summary(df: pd.DataFrame) -> str:
    """
    Make a human-readable summary of each column and its dtype.
    Example: 'age (int64)\nsalary (float64)...'
    """
    lines = []
    for col, dtype in df.dtypes.items():
        lines.append(f"{col} ({dtype})")
    return "\n".join(lines)


def _make_viz_agent(csv_path: str, df: pd.DataFrame):
    """
    Create an agent that can execute Python code (via PythonREPLTool)
    to read the CSV and generate charts.
    """
    llm = _create_llm()
    tools = [PythonREPLTool()]

    # High-level behaviour of the agent
    system_instruction = """
    You are a careful data-visualization assistant.
    - When you see Python code, you MUST run it using the provided Python tool.
    - Only use tools when needed to solve the task.
    - Do not print explanations, just execute plotting code when appropriate.
    """.strip()

    # Short description of the dataset for the prompt
    column_overview = _build_column_summary(df)

    prompt = f"""
You are given a tabular dataset saved as a CSV file at path: '{csv_path}'.

Column names and dtypes:
{column_overview}

Your job:
1. Load the dataset using pandas (e.g., `import pandas as pd` then `df = pd.read_csv('{csv_path}')`).
2. Create 2 or 3 meaningful charts using matplotlib or seaborn.
   - Examples: bar plot, line plot, histogram, box plot, etc.
   - Choose plots that make sense based on the column types.
3. For each figure, call `plt.savefig()` with the following names:
   - First figure: 'chart1.png'
   - Second figure: 'chart2.png'
   - Third figure (optional): 'chart3.png'
4. Do NOT call `plt.show()`.
5. IMPORTANT: Your final answer MUST be ONLY valid Python code.
   - No backticks
   - No explanations
   - No comments
"""

    # Build the agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True,
        verbose=True,
        agent_kwargs={
            "system_message": system_instruction
        },
    )

    return agent, prompt


def graph_generator(df: pd.DataFrame):
    """
    Take a dataframe, save it temporarily as CSV,
    ask the LLM+PythonREPL agent to generate charts,
    and return the list of saved image paths (chart1.png, chart2.png, chart3.png).
    """
    # 1. Save DF to a temporary CSV file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
        csv_path = temp_file.name
        df.to_csv(csv_path, index=False)

    # 2. Create agent + prompt based on this dataset
    agent, instruction = _make_viz_agent(csv_path, df)

    # 3. Run the agent – this should execute Python that saves chart images
    _ = agent.run(instruction)

    # 4. Collect paths of generated charts
    generated_images = []
    for i in range(1, 4):
        filename = f"chart{i}.png"
        if os.path.exists(filename):
            generated_images.append(filename)

    return generated_images
