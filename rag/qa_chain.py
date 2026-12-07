from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def main():
    # 1. 加载本地向量数据库
    db_dir = "data/faiss_index"
    embeddings = OllamaEmbeddings(model="qwen2.5")
    vector_db = FAISS.load_local(db_dir, embeddings, allow_dangerous_deserialization=True)

    # 2. 配置本地 Ollama Qwen2.5 LLM
    llm = Ollama(model="qwen2.5")   # 自动走 http://localhost:11434 接口

    # 3. 构建检索增强问答链（RAG）
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",          # 直接拼到一起问LLM
        retriever=vector_db.as_retriever(search_kwargs={"k": 3}),  # 取最相关3段
        return_source_documents=True
    )

    print("RAG 问答系统已启动，输入你的问题：")
    while True:
        query = input("\n问题: ")
        if query.lower() in ["quit", "exit"]:
            break
        result = qa(query)
        print("\n【答案】:", result['result'])
        print("------")
        print("检索到的知识片段：")
        for doc in result['source_documents']:
            print("-", doc.page_content)

if __name__ == "__main__":
    main()
