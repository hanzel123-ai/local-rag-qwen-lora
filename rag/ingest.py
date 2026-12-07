import os
from langchain_community.document_loaders import TextLoader, PDFPlumberLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

def load_document(file_path):
    ext = file_path.lower().split('.')[-1]
    if ext == "txt":
        return TextLoader(file_path, encoding="utf-8").load()
    elif ext == "pdf":
        return PDFPlumberLoader(file_path).load()
    elif ext == "docx":
        return Docx2txtLoader(file_path).load()
    else:
        raise ValueError("只支持TXT、PDF、DOCX格式！")

def split_docs(docs, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)

def embed_and_store(splits, db_dir="data/faiss_index"):
    embeddings = OllamaEmbeddings(model="qwen2.5")
    vector_db = FAISS.from_documents(splits, embeddings)
    vector_db.save_local(db_dir)
    print(f"知识库已保存到: {db_dir}")

if __name__ == "__main__":
    file_path = input("请输入要入库的文档路径（支持txt/pdf/docx）：")
    docs = load_document(file_path)
    print(f"文档读取成功，共{len(docs)}段。")
    splits = split_docs(docs)
    print(f"文本分段完成，共{len(splits)}条。")
    embed_and_store(splits)
