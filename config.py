"""
Configuration file for Product Scraper
========================================

This file contains all the control variables and settings that can be modified
without touching the main scraper code. Adjust these values to customize
the scraping behavior for different websites and use cases.
"""

# ============================================================================
# SCRAPER SETTINGS
# ============================================================================

# Gemini AI Model Configuration
# Primary model to use (will fallback to others if quota exceeded)
GEMINI_MODEL = "models/gemini-2.5-flash" 

# Fallback models (in order) if primary model hits quota/rate limits
# Will automatically switch to next model if quota exceeded
# Note: Invalid models will be automatically skipped
GEMINI_FALLBACK_MODELS = [
    "models/gemini-2.5-flash",
    "models/gemini-2.5-flash-lite",
    "models/gemini-3-flash-preview"  # Preview version - will be skipped if not available
]

# Browser Configuration
BROWSER_HEADLESS = True  # Set to False to see the browser window
BROWSER_VIEWPORT_WIDTH = 1920
BROWSER_VIEWPORT_HEIGHT = 1080
BROWSER_USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'

# ============================================================================
# TARGET WEBSITE CONFIGURATION
# ============================================================================

# Starting URL (category/listing page to start scraping from)
START_URL = "https://www.raymondsflowershop.com"

# Optional CSS selector to wait for before extracting content
# Useful if pages load content dynamically
# Example: ".product-list", "#products", "[data-products-loaded]"
WAIT_FOR_SELECTOR = None

# ============================================================================
# CRAWLING LIMITS
# ============================================================================

# Maximum number of listing pages to crawl
# Set to a lower number for testing, higher for full crawl
MAX_LISTING_PAGES = 2  # Recommended: 100 for full crawl, 2-5 for testing

# Maximum number of product detail pages to scrape concurrently
# Higher = faster but more resource-intensive and may trigger rate limits
# Lower = slower but more respectful to the server
MAX_CONCURRENT_PRODUCTS = 5  # Recommended: 3-10 depending on server capacity

# Maximum total number of products to scrape (for testing)
# Set to None or 0 to scrape all products found
# Set to a number (e.g., 5) to limit scraping for testing
MAX_PRODUCTS_TO_SCRAPE = 5  # Set to None for unlimited, or a number like 5 for testing

# ============================================================================
# TIMEOUTS AND DELAYS
# ============================================================================

# Page load timeout (milliseconds)
PAGE_LOAD_TIMEOUT = 30000  # 30 seconds

# Selector wait timeout (milliseconds)
SELECTOR_WAIT_TIMEOUT = 15000  # 15 seconds

# Delay after page load to allow dynamic content to render (seconds)
PAGE_RENDER_DELAY = 2

# Delay between scraping multiple listing pages (seconds)
# Be respectful to the server
DELAY_BETWEEN_LISTING_PAGES = 2

# Delay between batches of product detail pages (seconds)
DELAY_BETWEEN_PRODUCT_BATCHES = 1

# Delay between crawling listing pages during discovery (seconds)
DELAY_BETWEEN_DISCOVERY_PAGES = 1

# ============================================================================
# AI EXTRACTION SETTINGS
# ============================================================================

# Maximum number of retry attempts for AI extraction API calls
MAX_RETRIES = 3

# Exponential backoff base for retries (seconds)
# Retry delays: 2s, 4s, 8s, etc.
RETRY_BACKOFF_BASE = 2

# Maximum HTML length to send to AI (characters)
# Larger = more context but more tokens/cost
# Smaller = less context but cheaper/faster
MAX_HTML_LENGTH_FOR_AI = 20000  # 20k characters

# Maximum text content length for product detail extraction (characters)
MAX_TEXT_CONTENT_LENGTH = 15000  # 15k characters

# Content prioritization settings
# When content exceeds max length, prioritize critical fields
ENABLE_SMART_PRIORITIZATION = True  # Enable intelligent content prioritization

# Priority order for content (when truncation is needed):
# 1. Critical: Headings, prices, images, structured data (always kept)
# 2. Important: Descriptions, specs, features (kept if space allows)
# 3. Other: Everything else (kept if significant space remains)
PRIORITIZE_CRITICAL_FIELDS = True  # Always preserve critical fields (name, price, images, description)

# Use text extraction for listing pages (much more token-efficient)
# Text extraction is ~3-5x more token-efficient than HTML
USE_TEXT_EXTRACTION_FOR_LISTINGS = True  # Recommended: True for 60-70% token savings

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

# Output file name for scraped products
OUTPUT_FILE = "products.json"

# Debug: Save filtered HTML for inspection
# Set to True to save filtered HTML to filtered_html_debug.html
DEBUG_HTML = False  # Set to True to enable debug HTML output

# ============================================================================
# EXTRACTION SCHEMAS
# ============================================================================

# Schema for product listing pages (basic info extracted from category pages)
LISTING_SCHEMA = {
    "product_name": "string - full product title",
    "price": "number - numeric price value",
    "currency": "string - currency code (USD, EUR, etc)",
    "sku": "string - product SKU or ID",
    "image_url": "string - main product image URL",
    "availability": "string - in stock, out of stock, etc",
    "description": "string - brief product description",
    "url": "string - product detail page URL"
}

# Comprehensive schema for product detail pages
# Modify these fields based on what information you want to extract
DETAIL_SCHEMA = {
    "product_name": "string - full product title",
    "price": "number - numeric price value",
    "currency": "string - currency code",
    "sku": "string - product SKU or ID",
    "main_image_url": "string - main product image URL",
    "gallery_images": "array of strings - all product image URLs",
    "availability": "string - in stock, out of stock, pre-order, etc",
    "description": "string - full detailed product description",
    "short_description": "string - brief summary if available",
    "specifications": "object - product specifications (dimensions, weight, materials, etc)",
    "features": "array of strings - product features or highlights",
    "reviews": "object - review information if available (rating, count, etc)",
    "categories": "array of strings - product categories",
    "tags": "array of strings - product tags",
    "related_products": "array of strings - URLs of related products if available",
    "shipping_info": "string - shipping information",
    "return_policy": "string - return policy information",
    "warranty": "string - warranty information",
    "additional_info": "object - any other relevant product information",
    "url": "string - product detail page URL"
}

# ============================================================================
# ADVANCED SETTINGS
# ============================================================================

# Product link patterns for URL discovery
# These patterns help identify product detail page URLs
PRODUCT_LINK_PATTERNS = [
    r'/product/',
    r'/prod',
    r'/p_',
    r'/item/',
    r'/detail/',
]

# Pagination link keywords for discovering next pages
PAGINATION_KEYWORDS = ['next', 'more', '>', '→']

# Sidebar/filter keywords to exclude from HTML
SIDEBAR_KEYWORDS = ['sidebar', 'filter', 'facet', 'nav-filter', 'm-product-sidebar']

# Essential URL parameters to keep during normalization
# Other tracking parameters will be removed
ESSENTIAL_URL_PARAMS = ['skuId', 'sku', 'id', 'productId', 'prodId', 'itemId']

# ============================================================================
# SCRAPING MODE
# ============================================================================

# Scraping mode: "full" or "listing_only"
# - "full": Discover all products and scrape detail pages (RECOMMENDED)
# - "listing_only": Only scrape listing pages (faster but less detailed)
SCRAPING_MODE = "full"  # Options: "full", "listing_only"
