from langchain_core.vectorstores import VectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv('./realistic_restaurant_reviews.csv')
embeddings = OllamaEmbeddings(
    model="mxbai-embed-large"
)
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings,
)

if add_documents:
    documents = []
    ids = []
    for index, row in df.iterrows():
        document = Document(page_content=row['Title'] + " " + row['Review'],
                            metadata={"rating": row['Rating'], "date": row['Date']},
                            id = str(index))
        documents.append(document)
        ids.append(str(index))

    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(
    search_kwargs = {"k": 5}
)
