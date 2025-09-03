
from icrawler.builtin import GoogleImageCrawler

google_crawler = GoogleImageCrawler(storage={'root_dir': 'mines'})
google_crawler.crawl(keyword="PFM-1 butterfly mine", max_num=100, file_idx_offset='auto')