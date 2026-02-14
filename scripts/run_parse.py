import requests
import pandas as pd
from time import sleep

import os, sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.data_io import save_hh_csv

try:
    from IPython.display import display
except Exception:
    def display(x):
        print(x)


URL = "https://api.hh.ru/vacancies"
HEADERS = {"User-Agent": "ml-lab-parser/1.0"}

BASE_PARAMS = {
    "text": "python OR разработчик OR программист",
    "area": "1",             
    "only_with_salary": "true",
    "per_page": 100,
    "page": 0,
}


def fetch_page(page: int):
    params = dict(BASE_PARAMS, page=page)
    r = requests.get(URL, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


def normalize_item(v):
    s = v.get("salary") or {}
    if s.get("currency") != "RUR":
        return None

    salary_from = s.get("from")
    salary_to = s.get("to")

    if salary_from and salary_to:
        salary_mid = (salary_from + salary_to) / 2
    else:
        salary_mid = salary_from or salary_to

    return {
        "vacancy_id": v.get("id"),
        "name": v.get("name"),
        "area": (v.get("area") or {}).get("name"),
        "employer": (v.get("employer") or {}).get("name"),
        "experience": (v.get("experience") or {}).get("name"),
        "employment": (v.get("employment") or {}).get("name"),
        "schedule": (v.get("schedule") or {}).get("name"),
        "salary_from": salary_from,
        "salary_to": salary_to,
        "salary_mid": salary_mid,
        "published_at": v.get("published_at"),
        "req_len": len((v.get("snippet") or {}).get("requirement") or ""),
        "resp_len": len((v.get("snippet") or {}).get("responsibility") or ""),
    }


def process_items(items, rows):
    for it in items:
        item = normalize_item(it)
        if item is not None:
            rows.append(item)


def main():
    rows = []

    first = fetch_page(0)
    total_pages = first.get("pages", 1)

    print("Всего страниц:", total_pages)

    process_items(first.get("items", []), rows)

    page = 1
    while len(rows) < 1200 and page < total_pages:
        data = fetch_page(page)
        process_items(data.get("items", []), rows)
        if page % 5 == 0:
            print(f"Страница {page}, собрано строк: {len(rows)}")
        page += 1
        sleep(0.2)

    print("Итого собрано строк:", len(rows))

    df = pd.DataFrame(rows)

    df["salary_from"] = pd.to_numeric(df["salary_from"], errors="coerce").astype("Int64")
    df["salary_to"] = pd.to_numeric(df["salary_to"], errors="coerce").astype("Int64")
    df["salary_mid"] = pd.to_numeric(df["salary_mid"], errors="coerce")

    df["salary_mid_k"] = df["salary_mid"] / 1000.0

    save_hh_csv(df, "hh_data.csv")

    print("Файл сохранён: hh_data.csv")
    print("Размер датасета:", df.shape)
    display(df.head())

    print("Типы данных:")
    print(df.dtypes)

    print("\nПропуски по колонкам:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()
