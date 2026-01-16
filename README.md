# Product Scraper

A Python scraper that uses Gemini AI to extract product information from e-commerce websites.

## Setup

### 1. Create Virtual Environment
```bash
python -m venv venv
```

### 2. Activate Virtual Environment
**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
playwright install chromium
```

### 4. Set Up API Key
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_api_key_here
```

## Running

```bash
python scraper.py
```

## Configuration

All settings are in **`config.py`**. Key settings to change:

### Basic Settings
- **`START_URL`** (line 38): Website URL to scrape
- **`MAX_PRODUCTS_TO_SCRAPE`** (line 61): Limit products for testing (set to `None` for unlimited)
- **`MAX_LISTING_PAGES`** (line 51): Number of listing pages to crawl

### Testing Limits
- **`MAX_PRODUCTS_TO_SCRAPE = 5`**: Limits to 5 products (set to `None` for unlimited, or a number like 5 for testing)
- **`MAX_LISTING_PAGES = 2`**: Limits to 2 pages (for testing)

- Set to higher values or `None` for full scraping

### Model Settings
- **`GEMINI_MODEL`** (line 16): Primary AI model
- **`GEMINI_FALLBACK_MODELS`** (line 21): Fallback models if quota exceeded

### Debug
- **`DEBUG_HTML = True`** (line 128): Saves filtered HTML to `filtered_html_debug.html`

### Output
- **`OUTPUT_FILE`** (line 124): Output JSON file name

## Output

Scraped products are saved to `products.json` (or filename set in `OUTPUT_FILE`).
