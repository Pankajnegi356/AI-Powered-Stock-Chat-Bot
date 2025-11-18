import streamlit as st
import os
import numpy as np
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Nifty 50 mapping
company_map = {
    "adani enterprises": "ADANIENT",
    "adani ports": "ADANIPORTS",
    "apollo hospitals": "APOLLOHOSP",
    "asian paints": "ASIANPAINT",
    "axis bank": "AXISBANK",
    "bajaj auto": "BAJAJ-AUTO",
    "bajaj finance": "BAJFINANCE",
    "bajaj finserv": "BAJAJFINSV",
    "bharat electronics": "BEL",
    "bharti airtel": "BHARTIARTL",
    "cipla": "CIPLA",
    "coal india": "COALINDIA",
    "dr reddy's laboratories": "DRREDDY",
    "eicher motors": "EICHERMOT",
    "grasim industries": "GRASIM",
    "hcl technologies": "HCLTECH",
    "hdfc bank": "HDFCBANK",
    "hdfc life": "HDFCLIFE",
    "hero motocorp": "HEROMOTOCO",
    "hindalco industries": "HINDALCO",
    "hindustan unilever": "HINDUNILVR",
    "icici bank": "ICICIBANK",
    "indusind bank": "INDUSINDBK",
    "infosys": "INFY",
    "itc": "ITC",
    "jio financial services": "JIOFIN",
    "jsw steel": "JSWSTEEL",
    "kotak mahindra bank": "KOTAKBANK",
    "larsen & toubro": "LT",
    "mahindra & mahindra": "M&M",
    "maruti suzuki": "MARUTI",
    "nestle india": "NESTLEIND",
    "ntpc": "NTPC",
    "oil and natural gas corporation": "ONGC",
    "power grid": "POWERGRID",
    "reliance industries": "RELIANCE",
    "sbi life insurance": "SBILIFE",
    "shriram finance": "SHRIRAMFIN",
    "state bank of india": "SBIN",
    "sun pharma": "SUNPHARMA",
    "tata consultancy services": "TCS",
    "tata consumer products": "TATACONSUM",
    "tata motors": "TMPV",
    "tata steel": "TATASTEEL",
    "tech mahindra": "TECHM",
    "titan company": "TITAN",
    "trent": "TRENT",
    "ultratech cement": "ULTRACEMCO",
    "wipro": "WIPRO",
    "zomato": "ETERNAL"
}

def get_symbol(user_input):
    user_input = user_input.strip().lower()
    return company_map.get(user_input, user_input.upper())

# Page config
st.set_page_config(
    page_title="AI Powered Stock Chat Bot",
    page_icon="🤖",
    layout="wide"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# App header
st.title("🤖 AI Powered Stock Chat Bot")
st.caption("Ask me about any Nifty 50 company for investment analysis")

# Display chat messages in a container
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

# Chat input at bottom
user_query = st.chat_input("Enter a company name (e.g., Reliance, TCS, Infosys)...")

if user_query:
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Display user message
    with st.chat_message("user"):
        st.write(user_query)
    
    # Show assistant is thinking
    with st.chat_message("assistant"):
        with st.spinner(f"Analyzing {user_query}..."):
            symbol = get_symbol(user_query)

            url_nse = f"https://www.screener.in/company/{symbol}/consolidated/"
            url_yahoo = f"https://finance.yahoo.com/quote/{symbol}.NS/news/"

            try:
                docs_nse = WebBaseLoader(url_nse).load()
                docs_yahoo = WebBaseLoader(url_yahoo).load()
            except Exception as e:
                error_msg = f"❌ Error loading data for {user_query}: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                st.stop()

            docs = docs_nse + docs_yahoo
            docs = docs[:50]

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = text_splitter.split_documents(docs)

            # Use FinBERT embeddings for better financial text understanding
            embeddings = HuggingFaceEmbeddings(
                model_name="yiyanghkust/finbert-tone",
                model_kwargs={'device': 'cuda'},
                encode_kwargs={'normalize_embeddings': True}
            )

            texts = [doc.page_content for doc in docs]
            meta_data = [doc.metadata for doc in docs]
            doc_embeddings = embeddings.embed_documents(texts)

            # Get embedding dimension (FinBERT = 768)
            dimension = 768

            # Create HNSW index
            import faiss

            hnsw_index = faiss.IndexHNSWFlat(dimension, 32)
            hnsw_index.hnsw.efConstruction = 200
            hnsw_index.hnsw.efSearch = 100

            # Add embeddings to HNSW index
            embeddings_array = np.array(doc_embeddings).astype('float32')
            hnsw_index.add(embeddings_array)

            # Create proper docstore and index mapping
            docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(docs)})
            index_to_docstore_id = {i: str(i) for i in range(len(docs))}

            # Create vectorstore with custom HNSW index
            vectorstore = FAISS(
                embedding_function=embeddings,
                index=hnsw_index,
                docstore=docstore,
                index_to_docstore_id=index_to_docstore_id
            )

            llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")

            custom_prompt = PromptTemplate(
                input_variables=["context", "question"],
                template="""
You are a smart financial advisor AI assistant. Give a brief sarcastic disclaimer and then use the following extracted context (from news and financial websites) to answer the user's question.
Your task is to provide a comprehensive investment analysis.

Context:
{context}

Question:
{question}

Please provide your analysis in the following format:

📊 CURRENT PRICE: [Extract and mention the current stock price from the context]

🔮 FUTURE PRICE PREDICTION: [Based on technical analysis, market trends, and news sentiment, provide a price prediction for the next 3-6 months]

📈 PRICE TARGET: [Provide a realistic price target range]

💼 INVESTMENT VERDICT: [Give a clear verdict - BUY / HOLD / SELL / AVOID] with reasoning based on:
- Current market sentiment
- Company fundamentals
- Technical indicators mentioned
- Key risks and opportunities

⚠️ KEY RISKS: [List main risks to consider]

💡 ALTERNATIVE INVESTMENTS: [Suggest 2-3 alternative companies in the same sector if applicable]

Make sure your analysis is data-driven, clear, and actionable.
"""
            )

            # Use the custom prompt
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(),
                chain_type_kwargs={"prompt": custom_prompt}
            )

            # Use a clear question for better context
            final_question = f"Should I invest in {user_query.title()}?"
            answer = qa.run(final_question)

            # Display the response
            st.write(answer)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": answer})