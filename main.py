from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
# LLM
llm = ChatOllama(model="qwen2.5:0.5b")

# Load documents
loader = TextLoader("data.txt")
docs = loader.load()

# Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

documents = text_splitter.split_documents(docs)

# Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Vector database
vectorstore = Chroma.from_documents(
    documents,
    embeddings
)

retriever = vectorstore.as_retriever()

# Prompt
prompt = ChatPromptTemplate.from_template(
"""
Answer the question based only on the context.

<context>
{context}
</context>

Question: {input}
"""
)

# Chains
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

print("Type 'exit' to quit.\n")

while True:
    query = input("You: ")

    if query.lower() in ["exit", "quit"]:
        break

    response = retrieval_chain.invoke({"input": query})

    print("Bot:", response["answer"])