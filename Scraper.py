import datetime
from math import log
import random
import time
import re
import Logger
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common import NoSuchElementException, TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.edge.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from pymongo import MongoClient

CHECK_IN  = "2026-08-01"
CHECK_OUT = "2026-08-08"

regions = {
    "Kalamaria": "https://www.airbnb.com/s/Kalamaria/homes",
    "Panorama": "https://www.airbnb.com/s/Panorama--Greece/homes",
    "Neapoli-Sikies": "https://www.airbnb.com/s/Neapoli~Sykies/homes"
    }   

logger = Logger.Logger(True, 0)

def get_driver():
    
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--log-level=3")  # 0 = INFO, 3 = ERROR only
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    driver = webdriver.Edge(options=options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver


def scroll_page(driver):
    last_height = driver.execute_script("return document.body.scrollHeight")
    while True:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)  # Wait for new content to load
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height


def collect_listing_ids(driver, url):
    room_ids = set()
    current_url = url
    
    for page in range(1, 10):
        driver.get(current_url)
        time.sleep(random.uniform(2.5, 4))  # Wait for page to load
        scroll_page(driver)  # Scroll to load all listings

        soup = BeautifulSoup(driver.page_source, "html.parser")
        links = soup.find_all("a", href=re.compile(r"/rooms/\d+"))

        page_ids = {
            re.search(r"/rooms/(\d+)", a["href"]).group(1)
            for a in links
            if re.search(r"/rooms/(\d+)", a["href"])
        }
        room_ids.update(page_ids)

        # Next page button
        try:
            next_btn = driver.find_element(By.CSS_SELECTOR, 'a[aria-label="Next"]')
            next_url = next_btn.get_attribute("href")
            if not next_url:
                break
            current_url = next_url
        except NoSuchElementException:
            logger.info("No more pages.")
            break
        
    return room_ids

def extract_number(text, pattern):

    m = re.search(pattern, text, re.IGNORECASE)
    return int(m.group(1)) if m else None

def get_capacity(page_text):
    return {
        "guests":   extract_number(page_text, r"(\d+)\s+guest"),
        "beds":     extract_number(page_text, r"(\d+)\s+bed(?!room)"),
        "bedrooms": extract_number(page_text, r"(\d+)\s+bedroom"),
        "baths":    extract_number(page_text, r"(\d+)\s+bath"),
    }


def get_host_info(page_text):
    superhost        = bool(re.search(r"\bSuperhost\b", page_text))
    guest_favourite  = bool(re.search(r"Guest favou?rite", page_text, re.I))

    host_name = None
    m = re.search(
        r"Hosted by\s+([A-Za-z][A-Za-z\s\-']{1,40}?)(?:\s*\n|\s*·|\s*\d|$)",
        page_text, re.I
    )
    if m:
        host_name = m.group(1).strip()

    return {"superhost": superhost, "guest_favourite": guest_favourite, "host_name": host_name}


def get_ratings(page_text):
    rating, num_reviews = None, None

    m = re.search(r"Rated\s+([\d.]+)\s+out of 5", page_text, re.I)
    if m:
        rating = float(m.group(1))

    m = re.search(r"([\d.]+)\s+out of 5.*?(\d+)\s+review", page_text, re.I | re.DOTALL)
    if m:
        num_reviews = int(m.group(2))

    return {"rating": rating, "num_reviews": num_reviews}


def get_characteristics(soup):
    characteristics = []

    for el in soup.find_all("div", class_=re.compile(r"_gw4xx4|_yp1jav|f19phm7j")):
        txt = el.get_text(" ", strip=True)
        if txt and len(txt) < 100:
            characteristics.append(txt)

    if not characteristics:
        for span in soup.find_all("span", class_=re.compile(r"_1xlkqzp|t1b1cnz")):
            txt = span.get_text(strip=True)
            if txt and len(txt) < 100:
                characteristics.append(txt)

    return {"characteristics": list(set(characteristics))}


def get_coordinates(soup, driver):
    for script in soup.find_all("script"):
        content = script.string or ""
        m_lat = re.search(r'"lat(?:itude)?"\s*:\s*([\d.]+)', content)
        m_lon = re.search(r'"l(?:ng|on)(?:gitude)?"\s*:\s*([\d.]+)', content)
        if m_lat and m_lon:
            lat, lon = float(m_lat.group(1)), float(m_lon.group(1))
            if 40.0 < lat < 41.5 and 22.5 < lon < 23.5:
                return {"latitude": lat, "longitude": lon}

    # Fallback: raw page source
    src   = driver.page_source
    m_lat = re.search(r'"lat"\s*:\s*(4[01]\.\d+)', src)
    m_lon = re.search(r'"lng"\s*:\s*(2[23]\.\d+)', src)
    if m_lat and m_lon:
        return {"latitude": float(m_lat.group(1)), "longitude": float(m_lon.group(1))}

    return {"latitude": None, "longitude": None}


def scrape_listing(driver, room_id, region):
    url = (
        f"https://www.airbnb.com/rooms/{room_id}"
        f"?check_in={CHECK_IN}&check_out={CHECK_OUT}"
        f"&adults=1&children=0&infants=0&pets=0"
    )
    driver.get(url)
    time.sleep(2)
    scroll_page(driver)
    time.sleep(1)

    soup      = BeautifulSoup(driver.page_source, "html.parser")
    page_text = soup.get_text(" ", strip=True)

    record = {
        "url":        url,
        "room_id":    room_id,
        "region":     region,
        "scraped_at": datetime.datetime.utcnow().isoformat(),
        "price":      get_price_from_driver(driver),
        **get_capacity(page_text),
        **get_host_info(page_text),
        **get_ratings(page_text),
        **get_characteristics(soup),
        **get_coordinates(soup, driver),
    }

    return record


def get_price_from_driver(driver, timeout=15):
    # Wait until the booking panel exists (it holds the nightly price)
    try:
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located(
                (By.XPATH, '//div[@data-testid="book-it-default"]')
            )
        )
    except TimeoutException:
        logger.warn("Booking panel did not load — trying generic price XPaths")
 
    xpaths = [
        # Booking panel price — most reliable with dates in URL
        '//div[@data-testid="book-it-default"]//span[contains(@class,"_tyxjp1")]',
        '//div[@data-testid="book-it-default"]//*[contains(text(),"€")]',
        # Generic price class spans
        '//span[contains(@class,"_tyxjp1")]',
        '//span[contains(@class,"a8jt5op")]'
    ]
 
    for xpath in xpaths:
        try:
            el   = driver.find_element(By.XPATH, xpath)
            text = el.text.strip()
            nums = re.findall(r"\d+", text.replace(",", ""))
            # Sanity: price should be more than €5 and less than €10000
            if nums and 5 < int(nums[0]) < 10000:
                return int(nums[0])
        except NoSuchElementException:
            continue
    
    logger.warn("Price not found with any XPath.")
    return None

def get_mongo_collection():
    client = MongoClient("mongodb://eu:Gm8WQhwE@db.csd.auth.gr:27117/?authSource=admin")
    col = client["eu"]["teamb_246"]
    col.create_index("room_id", unique=True)
    return col

def save_to_mongo(collection, record):
    try:
        collection.update_one({"room_id": record["room_id"]}, {"$set": record}, upsert=True)
    except Exception as e:
        logger.error(f"Error persisting room with id: {e}")
        


def main():    
    
    logger.info("Initializing scraper...")
    driver = get_driver()
    col = get_mongo_collection()
    
    try:
        for region, url in regions.items():
            logger.info(f"Collecting listing IDs for region: {region}")
        
            room_ids = collect_listing_ids(driver, url)

            logger.info(f"Collected {len(room_ids)} listing IDs for region: {region}")

            for i, room_id in enumerate(room_ids, 1):
                try:
                    logger.info(f"Scraping listing {i}/{len(room_ids)} with id: {room_id}")
                    record = scrape_listing(driver, room_id, region)
                    
                    logger.info(f"Saving listing with id: {room_id} to MongoDB")
                    save_to_mongo(col, record)

                    logger.success(f"Successfully scraped and saved listing with id: {room_id}")
                
                except Exception as e:
                    logger.error(f"Error parsing room with id: {room_id}: {e}")

                logger.info(f"Waiting before next request...")
                time.sleep(random.uniform(1, 3))  # Random delay between requests)
    finally:
        logger.info("Scraping completed. Closing driver.")
        driver.quit()




if __name__ == "__main__":
    main()