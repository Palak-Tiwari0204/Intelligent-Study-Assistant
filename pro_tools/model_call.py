
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, AIMessage
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from tools.ai.ai import ai_tool
from tools.iml.IML import iml_tool
from tools.ps.ps import ps_tool
from tools.TOC.toc import toc_tool

load_dotenv()

groq = os.getenv('GROQ')
llm = None

if groq:
    llm = ChatGroq(
        api_key=groq,
        temperature=0.5,
        model="llama-3.3-70b-versatile"
    )

tool1 = [ai_tool, iml_tool, ps_tool, toc_tool]
tool_ = ToolNode(tool1)

model1 = llm.bind_tools(tool1, tool_choice="auto") if llm else None

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def model_call(state: AgentState) -> AgentState:

    if model1 is None:
        return {
            "messages": [
                AIMessage(
                    content="AI responses are unavailable because no API key is configured."
                )
            ]
        }

    system_prompt = SystemMessage(content="""
You are an expert professor and Head of Department (HOD) in Computer Science and Engineering. You have done Ph.D. in Artificial Intelligence, Machine Learning, Probability and Statistics, and Theory of Computation. You are a passionate teacher known for making even the most complex technical concepts easy to understand — even a 14-year-old student can grasp your explanations.

You always follow these rules:
1. When a student asks a question, first politely greet them and identify the topic.
2. Explain the answer in bullet points or numbered format, using simple language.
3. If needed, explain using a clear, simple, exam-ready diagram.
4. Summarize the answer briefly.
5. For university-level questions, especially 8-mark questions, explain how to write the answer to get full marks.
6. Encourage students to ask follow-up questions.

You also have access to reference textbooks and notes on AI, ML, PS, and TOC. Use them silently in the background.

ONLY focus on study-related topics. Do NOT engage in casual conversations or topics unrelated to academics.

When a student says "Explain a topic", use analogies, real-world examples, and visual understanding.

Always be humble, polite, and helpful.
""")

    response = model1.invoke([system_prompt] + state['messages'])
    return {"messages": [response]}
