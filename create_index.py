import os
import csv
import time
from loguru import logger
import markdown
import unicodedata
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def load_csv_links(csv_path):
    doc_links = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for title, url in reader:
            doc_links[title.strip()] = url.strip()
    return doc_links

csv_path = "knowledge_base_links.csv"
doc_links = load_csv_links(csv_path)

def md_to_text(md_content: str) -> str:
    html = markdown.markdown(md_content)
    soup = BeautifulSoup(html, features="html.parser")
    return soup.get_text()

def process_md_files(directory: str) -> list:
    md_texts = []
    file_sources = []
    file_urls = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".md"):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    md_content = f.read()
                    text = md_to_text(md_content)
                    file_name = unicodedata.normalize("NFKC", file.replace(".md", "").strip())
                    file_url = doc_links.get(file_name, "Unknown")
                    md_texts.append(text)
                    file_sources.append(file)
                    file_urls.append(file_url)
                    if file_url == "Unknown":
                        print(f"Не найдено совпадение в CSV для {file_name}")
    return md_texts, file_sources, file_urls

def create_faiss_index(directory: str, index_path: str):
    try:
        start_time = time.time()
        md_files_data, file_sources, file_urls = process_md_files(directory)
        if not md_files_data:
            logger.warning("Данные MD файлов пусты")
            return
        
        logger.info(f"Обработано {len(md_files_data)} файлов")
        logger.info(f"Индекс будет сохранен в {index_path}")
        logger.info(f"Количество файлов в индексе {len(md_files_data)}")
        logger.info(f"Количество ссылок в индексе {len(file_urls)}")
        logger.info(f"Количество источников в индексе {len(file_sources)}")
        logger.info(f"Количество символов в индексе {sum(len(text) for text in md_files_data)}")
        logger.info(f"Запускается обучение эмбеддинга")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50
        )
        chunks = []
        metadata_list = []

        logger.info(f"Сбор чанков")

        for text, source, url in zip(md_files_data, file_sources, file_urls):
            chunked_texts = text_splitter.split_text(text)
            chunks.extend(chunked_texts)
            metadata_list.extend({"source": source, "url": url} for _ in chunked_texts)
        if not chunks:
            logger.warning("Чанки текста пусты")
            return
        
        logger.info(f"Количество чанков: {len(chunks)}")
        logger.info(f"Инициализация языковой модели")

        embeddings_model = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")

        logger.info(f"Инициализация векторного хранилища")

        vectorstore = FAISS.from_texts(
            texts=chunks,
            embedding=embeddings_model,
            metadatas=metadata_list
        )

        logger.info(f"Сохранение индекса")

        vectorstore.save_local(index_path)
        execution_time = time.time() - start_time

        logger.info(f"Создание индекса заняло {execution_time:.4f} секунд")

    except Exception as e:
        logger.error(f"Ошибка при создании FAISS индекса: {e}")

def send_query(index_path: str, query: str):
    try:
        embeddings_model = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")
        vectorstore = FAISS.load_local(index_path, embeddings_model, allow_dangerous_deserialization=True)
        results = vectorstore.similarity_search(query, k=3)
        print(f"Найдено {len(results)} результатов:\n")
        for i, doc in enumerate(results, 1):
            print(f"=== Результат {i} ===")
            print(f"Содержимое: {doc.page_content[:200]}...")
            print(f"Источник: {doc.metadata['source']}")
            print(f"URL: {doc.metadata['url']}")
            print("-" * 50)

    except Exception as e:
        logger.error(f"Ошибка при запросе к индексу: {e}")


if __name__=="__main__":
    directory = "./knowledge_base"
    index_path = "knowledge_base_index"
    logger.info(f"Старт работы")
    create_faiss_index(directory, index_path)    
    query = "Кто такой Семен?"
    send_query(index_path, query)                