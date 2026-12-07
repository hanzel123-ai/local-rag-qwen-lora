import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# 加载向量库
db_dir = "data/faiss_index"
embeddings = OllamaEmbeddings(model="qwen2.5")
vector_db = FAISS.load_local(db_dir, embeddings, allow_dangerous_deserialization=True)

# 加载本地模型
llm = Ollama(model="qwen2.5")

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

st.title("本地知识库问答系统（Qwen2.5 + FAISS + LangChain）")

query = st.text_input("请输入你的问题：")
if query:
    result = qa(query)
    st.subheader("【答案】")
    st.write(result['result'])
    st.subheader("检索到的知识片段：")
    for i, doc in enumerate(result['source_documents']):
        st.write(f"{i+1}. {doc.page_content}")
