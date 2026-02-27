import os
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

DATA_DIR = "D:/miracl_data"
os.makedirs(DATA_DIR, exist_ok=True)

def load_miracl_data(lang="ru"):
    try:
        print("Попытка загрузки датасета MIRACL...")
        dataset = load_dataset("miracl/miracl", lang, split="train")
        return dataset
    except Exception as e:
        print(f"Ошибка при загрузке: {e}")
        return None

def prepare_corpus(dataset):
    corpus = []
    if dataset is None:
        return corpus
    try:
        print("Обработка данных...")
        for data in dataset:
            if 'positive_passages' in data:
                for passage in data['positive_passages']:
                    corpus.append({
                        "docid": passage.get('docid', ''),
                        "title": passage.get('title', ''),
                        "text": passage.get('text', ''),
                        "query_id": data.get('query_id', ''),
                        "query": data.get('query', ''),
                        "type": "positive"
                    })
    except Exception as e:
        print(f"Ошибка при обработке данных: {e}")
    return corpus

def main():
    dataset = load_miracl_data("ru")
    if dataset is None:
        print("Не удалось загрузить данные.")
        return

    print("\nПроверка структуры данных:")
    try:
        print("Первый элемент датасета:", dataset[0].keys())
    except Exception as e:
        print(f"Не удалось прочитать данные: {e}")
        return

    corpus = prepare_corpus(dataset)
    if len(corpus) == 0:
        print("\nНе найдено подходящих документов.")
        if len(dataset) > 0:
            print("\nПример содержимого первого элемента:")
            print(dataset[0])
        return

    print(f"\nУспешно загружено {len(corpus)} документов")

    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

    index_path = os.path.join(DATA_DIR, "faiss_index_cosine.index")
    embeddings_path = os.path.join(DATA_DIR, "embeddings.npy")
    if not os.path.exists(index_path):
        print("\nСоздание семантического индекса (косинусное сходство)...")
        texts = [f"{doc['title']} {doc['text']}" for doc in corpus]
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)
        np.save(embeddings_path, embeddings)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner Product для косинусного сходства с нормализованными векторами
        index.add(embeddings)
        faiss.write_index(index, index_path)
        print(f"Индекс сохранен в {index_path}")
    else:
        print("\nЗагрузка существующего индекса...")
        index = faiss.read_index(index_path)
        embeddings = np.load(embeddings_path)

    def semantic_search(query, top_k=1):
        query_embedding = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        distances, indices = index.search(query_embedding.reshape(1, -1), top_k)
        results = []
        for idx, score in zip(indices[0], distances[0]):
            result = corpus[idx].copy()
            result["similarity"] = score  # Для косинусного сходства: 1 = идеально, -1 = противоположно
            results.append(result)
        return results

    while True:
        print("\n" + "=" * 50)
        query = input("Введите ваш запрос (или 'exit' для выхода): ")
        if query.lower() == 'exit':
            break

        results = semantic_search(query, top_k=1)
        if results:
            res = results[0]
            print(f"\nЛучший результат [Сходство: {res['similarity']:.3f}]")
            print(f"Заголовок: {res['title']}")
            print(f"Текст: {res['text'][:500]}...")  # Можно увеличить длину вывода
            print(f"Тип: {res['type']} | ID запроса: {res['query_id']}")
        else:
            print("Ничего не найдено.")

    print("\nРабота завершена.")

if __name__ == "__main__":
    main()
