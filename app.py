import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from stock_analysis import StockAnalyzer
from rag_engine import RAGEngine

# Initialize Resources
rag_engine = RAGEngine()
analyzer = StockAnalyzer()

def chat_response(message, history):
    response = rag_engine.ask(message)
    return response

def fetch_and_analyze(selected_tickers):
    if not selected_tickers:
        return "Please select at least one stock.", None, None, None
    
    # Fetch Data
    df = analyzer.fetch_data(selected_tickers)
    
    # Update RAG
    rag_engine.add_stock_data_to_knowledge_base(df)
    
    # Run Clustering
    X_scaled, yhat = analyzer.run_clustering(df)
    long_stocks, short_stocks = analyzer.get_recommendations()
    
    # Plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    clusters = np.unique(yhat)
    for cluster in clusters:
        row_ix = np.where(yhat == cluster)
        ax.scatter(X_scaled[row_ix, 0], X_scaled[row_ix, 1], label=f"Cluster {cluster}")
    
    ax.set_xlabel("Value")
    ax.set_ylabel("Quality")
    ax.legend()
    ax.set_title("Stock Clustering (Value vs Quality)")
    
    # Format recommendations
    rec_text = f"**Long Recommendations:** {', '.join(long_stocks)}\n\n**Short Recommendations:** {', '.join(short_stocks)}"
    
    return "Analysis Complete & Knowledge Base Updated!", df, fig, rec_text

# Get default tickers
default_tickers = analyzer.get_dow_tickers()
all_tickers = default_tickers + ["TSLA", "GOOGL", "META", "NFLX"]

# Build UI
with gr.Blocks(title="Peter Lynch Stock Assistant") as demo:
    gr.Markdown("# Peter Lynch Stock Assistant & Analyzer")
    
    with gr.Tab("ChatBot"):
        gr.Markdown("Ask questions about investment strategies or specific stock data (e.g., 'What is the PE ratio of AAPL?').")
        chat_interface = gr.ChatInterface(fn=chat_response)
        
    with gr.Tab("Stock Analysis"):
        gr.Markdown("Select stocks to analyze using Peter Lynch's principles (Clustering).")
        
        with gr.Row():
            ticker_input = gr.Dropdown(
                choices=all_tickers, 
                value=default_tickers, 
                multiselect=True, 
                label="Select Stocks"
            )
            analyze_btn = gr.Button("Fetch Data & Run Analysis")
        
        status_output = gr.Textbox(label="Status")
        
        with gr.Row():
            rec_output = gr.Markdown(label="Recommendations")
        
        with gr.Row():
            plot_output = gr.Plot(label="Clustering Plot")
            
        with gr.Row():
            data_output = gr.Dataframe(label="Financial Data")
            
        analyze_btn.click(
            fn=fetch_and_analyze,
            inputs=[ticker_input],
            outputs=[status_output, data_output, plot_output, rec_output]
        )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
