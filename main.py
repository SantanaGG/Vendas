import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Configuração da Página
st.set_page_config(page_title="IA Local", layout="centered")
st.header(" Llama 3")

# --- FUNÇÕES ---
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def get_vector_store(text):
    # Quebra texto
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    return vectorstore.as_retriever()

def process_question(retriever, question):
    llm = ChatOllama(model="llama3", temperature=0)
    
    # Template
    template = """Responda a pergunta baseada APENAS no contexto abaixo.
    
    Contexto:
    {context}
    
    Pergunta: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain.invoke(question)

# --- INTERFACE ---
pdf_docs = st.file_uploader("PDFs aqui", accept_multiple_files=True)

if pdf_docs:
    if st.button("Processar Documentos"):
        with st.spinner("Lendo ..."):
            raw_text = get_pdf_text(pdf_docs)
            
            # Se conseguiu ler texto
            if raw_text:
                st.session_state.retriever = get_vector_store(raw_text)
                st.success(" Deu certo.")
            else:
                st.warning("NAO deu certo")

# Pergunta
question = st.text_input("Faça uma pergunta sobre o documento:")

if question:
    if "retriever" in st.session_state:
        with st.spinner("Pensando..."):
            resposta = process_question(st.session_state.retriever, question)
            st.write("### Resposta:")
            st.write(resposta)
    else:
        st.warning("Processe os documentos primeiro")