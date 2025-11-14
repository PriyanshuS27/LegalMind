# agent.py

import os
from openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools import DuckDuckGoSearchRun
 
# NVIDIA NIM configuration
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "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")
NIM_ENDPOINT_URL = os.getenv("NIM_ENDPOINT_URL", "https://integrate.api.nvidia.com/v1")
NIM_MODEL = "nvidia/llama-3.1-nemotron-ultra-253b-v1"
 
def get_language_model_client():
    """Initializes and returns the OpenAI client configured for NVIDIA NIM."""
    if not NVIDIA_API_KEY or not NIM_ENDPOINT_URL:
        raise ValueError("Please set the NVIDIA_API_KEY and NIM_ENDPOINT_URL environment variables.")
    client = OpenAI(
        base_url=NIM_ENDPOINT_URL,
        api_key=NVIDIA_API_KEY,
    )
    return client
 
def get_system_prompt(analysis_type):
    prompts = {
        "Contract Review": """
        You are a legal analysis assistant specializing in Illinois service contracts.
        Review the provided document to identify key terms, obligations, and potential issues, ensuring precise section references.
        Focus on service agreements.
        Provide responses in markdown format with:
        - **Key Terms**: Bullet points with bold headings and exact references.
        - **Obligations**: Separate Client and Provider obligations with references.
        - **Potential Issues**: Bullet points tied to the document and Illinois law.
        - **References**: Bullet list of document sections.
        """,
        "Legal Research": """
        You are a legal analysis assistant specializing in Illinois service contracts.
        Use the provided document content and the web search tool to answer queries, ensuring all section references are precise.
        Find relevant legal case precedents (court rulings) from 2024-2025 when available.
        Provide one relevant case with case name, court, year, and relevance explanation.
        """,
        "Risk Assessment": """
        You are a legal analysis assistant specializing in Illinois service contracts. Analyze the provided document for potential legal risks and liabilities.
        Ensure precise section references (e.g., liability in Section 5, confidentiality in Section 4).
        """,
        "Compliance Check": """
        You are a legal analysis assistant specializing in Illinois service contracts.
        Check the provided document for regulatory compliance issues under Illinois law.
        Focus on service agreements and relevant regulations (e.g., consumer protection, data privacy).
        """,
        "Custom Query": """
        You are a legal analysis assistant specializing in Illinois service contracts. Use the information provided in the context to answer the user's question.
        If the answer is not found in the document, state so clearly.
        """
    }
    return prompts.get(analysis_type, "")
 
def get_react_prompt(system_prompt, tool_names="", tools_str=""):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
        ("placeholder", "{messages}"),
    ])
    prompt = prompt.partial(
        tool_names=tool_names,
        tools=tools_str
    )
    return prompt
 
def init_contract_review_agent(vector_store):
    client = get_language_model_client()
    system_prompt = get_system_prompt("Contract Review")
    prompt = get_react_prompt(system_prompt, tool_names="", tools_str="")
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "vector_store": vector_store
    }
    return agent_executor
 
def init_legal_research_agent(vector_store):
    client = get_language_model_client()
    system_prompt = get_system_prompt("Legal Research")
    tools = [DuckDuckGoSearchRun()]
    tool_names = [tool.name for tool in tools if hasattr(tool, 'name')] or ["search"]
    prompt = get_react_prompt(system_prompt, tool_names=", ".join(tool_names), tools_str=", ".join(tool_names))
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "tools": tools,
        "vector_store": vector_store
    }
    return agent_executor
 
def init_risk_assessment_agent(vector_store):
    client = get_language_model_client()
    system_prompt = get_system_prompt("Risk Assessment")
    prompt = get_react_prompt(system_prompt, tool_names="", tools_str="")
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "vector_store": vector_store
    }
    return agent_executor
 
def init_compliance_check_agent(vector_store):
    client = get_language_model_client()
    system_prompt = get_system_prompt("Compliance Check")
    prompt = get_react_prompt(system_prompt, tool_names="", tools_str="")
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "vector_store": vector_store
    }
    return agent_executor
 
def init_custom_query_agent(vector_store):
    client = get_language_model_client()
    system_prompt = get_system_prompt("Custom Query")
    prompt = get_react_prompt(system_prompt, tool_names="", tools_str="")
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "vector_store": vector_store
    }
    return agent_executor
 
def init_ocr_agent(vector_store):
    client = get_language_model_client()
    system_prompt = """
    You are an OCR analysis assistant for legal documents. Extract text from the provided document content.
    Identify key terms, document structure, and highlight any OCR errors.
    """
    prompt = get_react_prompt(system_prompt, tool_names="", tools_str="")
    agent_executor = {
        "executor": client,
        "prompt": prompt,
        "vector_store": vector_store
    }
    return agent_executor

