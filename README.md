# Peter Lynch Stock Assistant & Analyzer

This project is a GenAI-powered application that combines a RAG (Retrieval-Augmented Generation) ChatBot with a quantitative stock analysis tool based on Peter Lynch's investment principles.

## Features

### 1. Peter Lynch ChatBot (RAG)
*   **Interactive Q&A**: Ask questions about investment strategies, risk management, and market psychology.
*   **Knowledge Base**: Powered by a comprehensive dataset of over 500 Q&A pairs derived from Peter Lynch's philosophy (Risk Management, Timing, Psychology, etc.).
*   **Live Data Integration**: Can ingest real-time financial data into its knowledge base to answer specific questions about selected stocks.
*   **Tech Stack**: Uses `LangChain`, `FAISS` for vector storage, and `google/flan-t5-small` (via HuggingFace) for text generation.

### 2. Stock Analysis Dashboard
*   **Data Fetching**: Fetches real-time financial data for Dow Jones Industrial Average companies and other user-selected tickers using `yahooquery`.
*   **K-Means Clustering**: Implements a K-Means clustering algorithm to categorize stocks into "Value" vs "Quality" segments.
*   **Automated Recommendations**: Identifies "Long" (undervalued/high quality) and "Short" (overvalued/low quality) candidates based on cluster analysis.
*   **Visualization**: Interactive scatter plots to visualize stock clusters.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd GenAI_RAG_App
    ```

2.  **Create and activate a virtual environment** (Recommended):
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If you encounter issues with `pyarrow` or other build tools, ensure you have the necessary system libraries installed (e.g., `cmake`).*

## Usage

1.  **Run the Application**:
    ```bash
    source venv/bin/activate
    python app.py
    ```

2.  **Access the UI**:
    Open your web browser and navigate to `http://localhost:7860`.

3.  **Interact**:
    *   **ChatBot Tab**: Ask questions like "What is the PEG ratio?" or "How did Lynch handle the 1987 crash?".
    *   **Stock Analysis Tab**: Select stocks, click "Fetch Data & Run Analysis", and view the clustering results and recommendations.

## Project Structure

*   `app.py`: Main entry point. A Gradio application that hosts the UI and orchestrates the modules.
*   `rag_engine.py`: Handles the RAG pipeline.
    *   Loads the knowledge base from `data/q_a_set_Final.csv`.
    *   Initializes the LLM (`flan-t5-small`) and Vector Store (`FAISS`).
    *   Provides the `ask()` method for querying.
*   `stock_analysis.py`: Handles quantitative analysis.
    *   Fetches data using `yahooquery`.
    *   Preprocesses data and runs `KMeans` clustering.
    *   Generates Long/Short recommendations.
*   `data/q_a_set_Final.csv`: The primary knowledge base for the ChatBot.
*   `requirements.txt`: Python package dependencies.

## Technologies Used

*   **Frontend**: Gradio
*   **LLM & Embeddings**: HuggingFace Transformers, LangChain
*   **Vector Database**: FAISS
*   **Data Analysis**: Pandas, Scikit-Learn, NumPy
*   **Financial Data**: YahooQuery

## License

[MIT](https://choosealicense.com/licenses/mit/)
