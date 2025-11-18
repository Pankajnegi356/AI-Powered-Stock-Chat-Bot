

# 🤖 AI Powered Stock Chat Bot

A sophisticated AI-driven chatbot that provides comprehensive investment analysis for Nifty 50 companies using advanced RAG (Retrieval-Augmented Generation) technology.

**AI Powered Stock Chat Bot** is an intelligent, real-time investment advisory chatbot built using **LangChain**, **FAISS**, **Streamlit**, and **Groq LLMs**. This tool provides **clear, context-aware, and opinionated financial suggestions** about companies listed in the **NIFTY 50** index based on the latest scraped data from sources like **Screener.in** and **Yahoo Finance**.

Whether you're an investor, finance student, or just curious about the markets, **AI Powered Stock Chat Bot** makes it fun and insightful to evaluate Indian blue-chip stocks.

---

## ✨ Features

- **🔍 Real-time Data Analysis**: Fetches live data from Screener.in and Yahoo Finance
- **🧠 AI-Powered Insights**: Uses Groq's Llama 3.3 70B model for intelligent analysis
- **📊 Comprehensive Reports**: Provides current price, future predictions, and investment verdicts
- **💬 Chat Interface**: Interactive Streamlit-based chat experience
- **🎯 Nifty 50 Focus**: Specialized for India's top 50 companies
- **⚡ HNSW Vector Search**: Advanced similarity search using FAISS with HNSW indexing
- **📈 FinBERT Embeddings**: Financial domain-specific embeddings for better context understanding
- **🔍 Smart Company Mapping**: Automatically maps user input to the correct NIFTY 50 stock symbol (e.g., "reliance" → `RELIANCE`)
- **🗣️ Structured Analysis**: Provides:
  - 📊 Current stock price
  - 🔮 Future price predictions
  - 📈 Price targets
  - 💼 Investment verdict (BUY/HOLD/SELL/AVOID)
  - ⚠️ Key risks
  - 💡 Alternative investments

---

## 🏗️ Architecture

```
User Query → Document Loading → Text Splitting → FinBERT Embeddings → 
HNSW Vector Store → Similarity Search → Context Retrieval → 
Groq LLM → Structured Investment Analysis
```

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **LLM**: Groq (Llama 3.3 70B Versatile)
- **Embeddings**: FinBERT (`yiyanghkust/finbert-tone`)
- **Vector Database**: FAISS with HNSW indexing
- **Data Sources**: Screener.in, Yahoo Finance
- **Framework**: LangChain

## 📋 Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Groq API Key

---

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-powered-stock-chat-bot.git
   cd ai-powered-stock-chat-bot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Run the application**
   ```bash
   streamlit run niftybot.py
   ```

## 📦 Requirements

Create a `requirements.txt` file with:
```txt
streamlit
python-dotenv
langchain
langchain-groq
langchain-community
langchain-huggingface
faiss-cpu
numpy
sentence-transformers
```

## 🎯 Usage

1. **Launch the app** using `streamlit run niftybot.py`
2. **Enter a company name** (e.g., "Reliance", "TCS", "Infosys")
3. **Get comprehensive analysis** including:
   - 📊 Current stock price
   - 🔮 Future price predictions
   - 📈 Price targets
   - 💼 Investment verdict (BUY/HOLD/SELL/AVOID)
   - ⚠️ Key risks
   - 💡 Alternative investments

## 🏢 Supported Companies

All Nifty 50 companies including:
- Reliance Industries
- Tata Consultancy Services
- HDFC Bank
- Infosys
- ICICI Bank
- Bharti Airtel
- Asian Paints
- Bajaj Finance
- And 42+ more...

## 🔧 Configuration

### HNSW Parameters
```python
hnsw_index = faiss.IndexHNSWFlat(dimension, 32)  # M=32 connections
hnsw_index.hnsw.efConstruction = 200  # Build quality
hnsw_index.hnsw.efSearch = 100        # Search quality
```

### Text Chunking
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

## 📊 Sample Output

```
📊 CURRENT PRICE: ₹2,845.60

🔮 FUTURE PRICE PREDICTION: Expected to reach ₹3,200-3,400 in next 6 months

📈 PRICE TARGET: ₹3,250 (14% upside potential)

💼 INVESTMENT VERDICT: BUY
- Strong quarterly results with 15% revenue growth
- Robust digital transformation initiatives
- Expanding market share in retail segment

⚠️ KEY RISKS:
- Regulatory changes in telecom sector
- Oil price volatility impact
- Global economic slowdown concerns

💡 ALTERNATIVE INVESTMENTS:
- Bharti Airtel (Telecom sector)
- ONGC (Energy sector)
- Asian Paints (Consumer goods)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This chatbot is for educational and informational purposes only. The investment advice provided is based on publicly available data and AI analysis. Always consult with qualified financial advisors before making investment decisions. Past performance does not guarantee future results.

## 🙏 Acknowledgments

- **Groq** for providing fast LLM inference
- **Hugging Face** for FinBERT embeddings
- **FAISS** for efficient vector similarity search
- **LangChain** for RAG framework
- **Streamlit** for the interactive web interface

## 📞 Support

For support, email negipankaj1712@gmail.com or create an issue in this repository.

---

**⭐ Star this repository if you found it helpful!**

---



