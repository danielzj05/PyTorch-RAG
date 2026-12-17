from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import time
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


def get_pytorch_doc_urls():
    """Find generated PyTorch API pages linked from the neural-network index."""
    base_url = "https://docs.pytorch.org/docs/stable/"
    navigation_pages = ["nn.html"]
    doc_urls = []

    for nav_page in tqdm(navigation_pages, desc="Crawling nav pages"):
        url = urljoin(base_url, nav_page)
        print(f"\nCrawling: {url}")

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")
            if soup.title and soup.title.get_text(strip=True).startswith("Redirecting"):
                canonical = soup.find("link", rel="canonical", href=True)
                if canonical:
                    url = urljoin(response.url, canonical["href"])
                    response = requests.get(url, timeout=10)
                    response.raise_for_status()
                    soup = BeautifulSoup(response.content, "html.parser")

            for link in soup.find_all("a", href=True):
                href = link["href"]
                if "generated/" in href:
                    doc_urls.append(urljoin(response.url, href))

            time.sleep(0.5)
        except requests.RequestException as error:
            print(f"Error crawling {url}: {error}")

    unique_urls = sorted(set(doc_urls))
    print(f"Found {len(unique_urls)} documentation pages")
    return unique_urls


def scrape(url):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")

    match = re.search(r"/([\w.]+)\.html?$", url)
    section_id = match.group(1).replace(".", "-") if match else None
    section = soup.find("div", id=section_id) if section_id else None
    if section is None and match:
        section_id = match.group(1).rsplit(".", 1)[-1].lower()
        section = soup.find("section", id=section_id)
    if section:
        signature = section.find("dt")
        description = section.find("dd")
        parts = []
        if signature:
            parts.append(signature.get_text())
        if description:
            parts.append(description.get_text())
        return "\n\n".join(parts)

    function = soup.find("dl", class_="function")
    if function:
        signature = function.find("dt")
        description = function.find("dd")
        parts = []
        if signature:
            parts.append(signature.get_text())
        if description:
            parts.append(description.get_text())
        return "\n\n".join(parts)

    return soup.get_text()


def scrape_and_save_pytorch_docs():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(repo_root, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Writing raw files to: {raw_dir}")

    urls = get_pytorch_doc_urls()
    pages_scraped = 0

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(scrape, url): url for url in urls}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Scraping and saving docs"):
            url = futures[future]
            try:
                content = future.result()
                cleaned_content = re.sub(r"\s+", " ", content).strip()

                doc_path = urlsplit(url).path.split("/generated/", 1)[1]
                func_name = os.path.splitext(doc_path)[0].replace("/", "__")
                out_path = os.path.join(raw_dir, f"{func_name}.txt")
                with open(out_path, "w", encoding="utf-8") as file:
                    file.write(f"Source: {url}\n\n{cleaned_content}")

                pages_scraped += 1
            except requests.RequestException as error:
                print(f"Error scraping {url}: {error}")

    print(f"Pages scraped: {pages_scraped}")
    print(f"Saved documentation to {raw_dir}")


if __name__ == "__main__":
    scrape_and_save_pytorch_docs()
