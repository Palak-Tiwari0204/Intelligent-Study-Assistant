
import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from pinecone import Pinecone
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_classic.tools.retriever import create_retriever_tool

load_dotenv()

pine_cone = os.getenv('PINE_CONE')
groq = os.getenv('GROQ')
hugging_face = os.getenv("HUGGING_FACE")
host_bg = os.getenv('HOST_BG')

llm = None
if groq:
    llm = ChatGroq(
        model='llama-3.3-70b-versatile',
        api_key=groq,
        temperature=0.7
    )

embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"token": hugging_face}
)

retriever = None

if pine_cone and host_bg:
    pc = Pinecone(api_key=pine_cone)
    index = pc.Index("ai", host=host_bg)
    vector = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        text_key='page_content'
    )
    retriever = vector.as_retriever()

def ai_tool():
    """Tool for answering academic AI questions using textbook content."""

    if retriever is None:
        raise RuntimeError("AI retrieval unavailable: Pinecone credentials not configured.")

    retriever_tool = create_retriever_tool(
        retriever,
        'AI Professor',
        'Behave like a strict AI professor. Answer academic questions based on textbook content in an 8-mark format.'
    )
    return retriever_tool
