from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_chroma import Chroma

pdf_files = [
    "data/Annual report FY24 Vi.pdf",
    "data/Annual report FY22 Vi.pdf",
    "data/Annual report FY21 Vi.pdf",
    "data/Annual report FY23 Vi.pdf",
    "data/Annual report FY25 Vi.pdf"
]

model_name = "BAAI/bge-small-en"
model_kwargs = {"device": "cpu"}
encode_kwargs = {"normalize_embeddings": True}
hf = HuggingFaceBgeEmbeddings(
    model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)

vector_store = Chroma(
    collection_name="example_collection_3",
    embedding_function=hf,
    persist_directory="./chroma_lagchain_db",  
)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

for pdf in pdf_files:
    print(f"Processing {pdf}...")
    try:
        reader = PdfReader(pdf)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
            
        texts = text_splitter.split_text(text)
        print(f"Adding {len(texts)} chunks from {pdf} to Chroma...")
        
        # Add texts in batches to avoid overwhelming the memory/CPU
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            vector_store.add_texts(texts=batch)
            print(f"  Added batch {i//batch_size + 1}")
    except Exception as e:
        print(f"Error processing {pdf}: {e}")

print("Done creating the database.")