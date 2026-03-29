# Vodafone Idea RAG Agent

A Retrieval-Augmented Generation (RAG) agent that can answer financial questions about Vodafone Idea by querying chunks of text from multiple years of their Annual Reports.

## Setup

1. **Install dependencies**:
    ```bash
    pip install -r req.txt
    ```

2. **Set up Environment Variables**:
   Create a `.env` file in the root directory based on `.env.example` (or configure the following keys):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Data Ingestion**:
   First, build the Vector Database from the provided PDF reports. The script chunk-processes the data to avoid memory constraints.
   ```bash
   python app.py
   ```
   *This command will create a Chroma DB (`chroma_lagchain_db`) containing the PDF embeddings from your `data/` folder.*

## Running the Agent

After the database is fully ingested and indexed, run the agent:

```bash
python agent.py
```

The agent will load the latest index and process query strings using Langchain embeddings and `llama-3.1-8b-instant` hosted on Groq to answer queries successfully.
