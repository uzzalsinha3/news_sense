import os
import asyncio
import warnings
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner,WebSearchTool, function_tool, set_tracing_disabled
import logfire
import requests
from newspaper import Article
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOpenAI  # Note: import from langchain_community
# from langchain_community.chat_models import ChatOllama
from langchain_ollama import ChatOllama


logfire.configure()
logfire.instrument_openai_agents()

# Load environment variables
load_dotenv()

BASE_URL = os.getenv("BASE_URL") 
API_KEY = os.getenv("API_KEY") 
MODEL_NAME = os.getenv("MODEL_NAME") 
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError(
        "Please set BASE_URL, API_KEY, and MODEL_NAME."
    )
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY")    

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
set_tracing_disabled(disabled=True)

warnings.filterwarnings("ignore", category=FutureWarning)

def fetch_full_article(url: str) -> str:
    try:
        article = Article(url)
        article.download()
        article.parse()
        # print(article.text[:500] )
        return article.text[:400]  # Limit to 1500 characters to keep response size reasonable
        
    except Exception as e:
        return f"Failed to fetch article: {e}"

@function_tool
def get_news(topic: str) -> str:
    """Get top 3 news details for topics on sports, tech and politics."""
    url = f"https://gnews.io/api/v4/search?q={topic}&token={GNEWS_API_KEY}&lang=en&max=3"
    response = requests.get(url)
    if response.status_code != 200:
        return f"Error fetching news: {response.status_code}"
    
    articles = response.json().get("articles", [])
    if not articles:
        return f"No news found for '{topic}'."

    result = []
    news_details = []
    for article in articles:
        full_text=fetch_full_article(article['url'])
        result.append(f"📰 {article['title']}\n🔗 {article['url']}")
        # print("full text:---",full_text)
        news_details.append(full_text)
    # print(f"news details: {news_details}")

    # Return or print final joined result
    ouput = "\n\n---\n\n".join(news_details)
    print(f"news details: {ouput[:1000]}...")  # Prevent overload in logs
    # return f"{ouput}\n\nPlease store this news data into the vector database."
    # return f"{ouput}\n\n✅ News content fetched. Ready for storage or summarization."
    return ouput


    

@function_tool
async def embed_and_store_news(texts: str) -> str:
    """
    Given combined news text, embed and store in FAISS vectorstore asynchronously.
    Returns confirmation message.
    """
    documents = [Document(page_content=txt) for txt in texts.split("\n\n---\n\n") if txt.strip()]
    if not documents:
        return "No valid news documents to embed."

    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = splitter.split_documents(documents)  # use chunks here
    # embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = FAISS.from_documents(chunks, embedding_model)
    vectorstore.save_local("faiss_news_db")
    # print(f"[DB_AGENT] Embedded and stored {len(chunks)} chunks from {len(documents)} documents.")
    return f"✅ Embedded and stored {len(chunks)} chunks from {len(documents)} articles in FAISS."

db_agent = Agent(
    name="Database Specialist",
    handoff_description="Specialist agent for storing news into database",
    instructions="""
    You are a database specialist and you will store the news in the vector database.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[embed_and_store_news],
    # output_type=HotelRecommendation
)

from agents import function_tool

@function_tool
def check_fact(claim: str) -> str:
    """Check whether a claim is true using news database and return justification."""

    # Reload the local FAISS vector store each time the tool is called
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    try:
        vectorstore = FAISS.load_local("faiss_news_db", embedding_model)
    except Exception as e:
        return f"❌ Failed to load vectorstore: {e}"

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOllama(model="gemma3", temperature=0.5)

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    result = rag_chain.invoke({"query": claim})

    sources = "\n".join([
        f"🔗 Source {i+1}: {doc.metadata.get('source', 'Unknown')}" 
        for i, doc in enumerate(result['source_documents'])
    ])

    return f"✅ Claim Analysis:\n{result['result']}\n\n📚 Sources:\n{sources or 'No source metadata available'}"


fact_checker_agent = Agent(
    name="Fact Checker",
    instructions="""
    You are a fact-checking assistant. A user will give you a statement or question (e.g., "Did Apple acquire OpenAI?").
    Use the vector database to retrieve relevant information and answer whether the claim is true or false,
    supported by sources.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[check_fact],
)

# RAW logic function (callable in your script)
def detect_intent_logic(query: str) -> str:
    lowered = query.lower()
    if any(keyword in lowered for keyword in ["is it true", "did", "was it", "are they", "were", "has", "have"]):
        return "fact_check"
    elif "summarize" in lowered or "summary" in lowered:
        return "summarize"
    elif any(k in lowered for k in ["what's happening", "trending", "news", "update", "happening in"]):
        return "get_news"
    return "unknown"


# TOOL version for the agent (DO NOT call this directly)
@function_tool
def detect_intent(query: str) -> str:
    """Determine if a query is a fact-checking question."""
    return detect_intent_logic(query)


# summarizer tool
@function_tool
def summarize_article(article_text: str) -> str:
    """
    Summarize a long article or news report into 3–5 bullet points.
    """
    if not article_text.strip():
        return "❌ No article text provided."

    prompt = f"""
    Please summarize the following news article into 3–5 concise bullet points:

    --- START ARTICLE ---
    {article_text}
    --- END ARTICLE ---

    Format:
    - Bullet 1
    - Bullet 2
    - Bullet 3
    """

    llm = ChatOllama(model="gemma3", temperature=0.3)
    return llm.invoke(prompt)


summarizer_agent = Agent(
    name="News Summarizer",
    handoff_description="Agent that summarizes news articles into bullet points.",
    instructions="""
    You are a summarization expert. When given an article, return a clear summary in 3–5 bullet points.
    Use the `summarize_article` tool to perform the task.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[summarize_article],
)

agent = Agent(
    name="Assistant", 
    instructions="""
    You are a helpful news assistant. You can:
    - Provide recent news (sports, tech, politics)
    - Use the `detect_intent` tool to classify user questions
    - If it's a fact-checking request, hand it off to the Fact Checker
    - If it's a summarization request, hand off to the News Summarizer
    - If it's a news request, call get_news and then hand off to the database agent and summarizer_agent 
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[get_news, detect_intent],
    handoffs=[db_agent, fact_checker_agent, summarizer_agent],  # 🆕 Added
)




async def main():
    # Step 1: Get news
    print("\n" + "="*50)
    query1 = "What's happening in the tech now?"
    print(f"QUERY: {query1}")
    result1 = await Runner.run(agent, query1)
    news_text = result1.final_output  # Save for summarization
    # Step 2: Fact-check (optional)
    query2 = "Is it true that Apple acquired OpenAI?"
    print("\n" + "="*50)
    print(f"QUERY: {query2}")
    result2 = await Runner.run(agent, query2)

    print("\nFINAL RESPONSE (Fact-check):")
    print(result2.final_output)

    # Step 3: Summarize the previously fetched news
    query3 = f"Summarize this news:\n{news_text}"
    print("\n" + "="*50)
    result3 = await Runner.run(agent, query3)

    print("\nFINAL RESPONSE (Summary):")
    print(result3.final_output)


if __name__ == "__main__":
    asyncio.run(main())