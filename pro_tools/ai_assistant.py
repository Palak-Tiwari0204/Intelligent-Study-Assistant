
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, AIMessage, FunctionMessage
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from predictive_files.ai import extract_text_from_file1
from predictive_files.iml import extract_text_from_file2
from predictive_files.toc import extract_text_from_file4
from predictive_files.ps import extract_text_from_file3
from langgraph.graph.message import add_messages
from langchain_core.prompts import PromptTemplate
from predictive_files.read_txt_file import read_txt_file
from langchain_core.tools import tool

load_dotenv()

groq = os.getenv('GROQ')
llm = None

if groq:
    llm = ChatGroq(
        api_key=groq,
        temperature=0.5,
        model="llama-3.3-70b-versatile"
    )

tools = [
    extract_text_from_file1,
    extract_text_from_file2,
    extract_text_from_file3,
    extract_text_from_file4,
    read_txt_file
]

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def ai_assistant(state: AgentState):
    messages = state["messages"]
    question = messages[-1].content

    if llm is None:
        return {
            "messages": [
                AIMessage(
                    content="AI responses are unavailable because no API key is configured."
                )
            ]
        }

    llm_with_tool = llm.bind_tools(tools)

    prompt = PromptTemplate(
        template="""
You are an intelligent AI assistant designed to help students analyze computer science subjects using syllabus and previous year question papers (PYQs).

Follow these instructions carefully:

1. If the user asks to predict important topics or questions from a specific subject and unit (e.g., "TOC unit 1"), then call the `similarity` tool to match syllabus with uploaded PYQs and give topic-wise importance.
2. If the user says they want to upload a question paper (e.g., "I want to upload a PDF"), respond with:
   "Please upload your question paper PDF. Make sure it contains a valid code like c1009289(022)."
3. If the uploaded PDF is valid and contains the code, call the tools to extract and store questions.
4. If the user's message is a greeting ("hi", "hello"), just greet them politely.
5. If the user provides their name or email information, acknowledge politely.
6. For any other unknown query, say: "Sorry, I don't know the answer to that."

If the user asks to see their syllabus, ask which subject and unit. If both are given, open the respective text file and use the read_txt_file tool.

Always keep your answers between 0 and 500 words.
Keep your responses student-friendly and helpful.

Question: {question}
""",
        input_variables=["question"]
    )

    chain = prompt | llm_with_tool
    response = chain.invoke({"question": question})

    if isinstance(response, AIMessage) and response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        for selected_tool in tools:
            if selected_tool.name == tool_name:
                tool_output = selected_tool.invoke(tool_args)
                break
        else:
            tool_output = "Tool not found."

        final_response = llm_with_tool.invoke({
            "question": question,
            "messages": [
                response,
                FunctionMessage(name=tool_name, content=str(tool_output))
            ]
        })

        return {"messages": [final_response]}

    return {"messages": [response]}
