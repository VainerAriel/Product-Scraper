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
# START_URL = "https://www.raymondsflowershop.com"
START_URL = "https://www.only-roses.co.uk/"
# START_URL = "https://flowerstore.ph/"

# Optional CSS selector to wait for before extracting content
# Useful if pages load content dynamically
# Example: ".product-list", "#products", "[data-products-loaded]"
WAIT_FOR_SELECTOR = None

# ============================================================================
# CRAWLING LIMITS
# ============================================================================

# Maximum number of listing pages to crawl
# Set to a lower number for testing, higher for full crawl
MAX_LISTING_PAGES = 1  # Recommended: 100 for full crawl, 2-5 for testing

# Maximum number of product detail pages to scrape concurrently
# Higher = faster but more resource-intensive and may trigger rate limits
# Lower = slower but more respectful to the server
MAX_CONCURRENT_PRODUCTS = 1  # Recommended: 3-10 depending on server capacity

# Maximum total number of products to scrape (for testing)
# Set to None or 0 to scrape all products found
# Set to a number (e.g., 5) to limit scraping for testing
MAX_PRODUCTS_TO_SCRAPE = 1  # Set to None for unlimited, or a number like 5 for testing

# ============================================================================
# TIMEOUTS AND DELAYS
# ============================================================================

# Page load timeout (milliseconds)
PAGE_LOAD_TIMEOUT = 60000  # 60 seconds (increased for slow-loading pages)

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

# ============================================================================
# VALIDATION & RETRY SETTINGS
# ============================================================================

# Enable validation and retry system for improved extraction quality
ENABLE_VALIDATION = True

# Minimum completeness score (0.0-1.0) - products below this will trigger retry
# 0.5 = 50% of fields must be populated
MIN_COMPLETENESS_SCORE = 0.5

# Maximum number of additional validation retries (beyond API retries)
# Each retry uses enhanced prompts focusing on missing fields
MAX_EXTRACTION_RETRIES = 2

# Backoff delays between validation retries (seconds)
# Will use these delays in order: [2s, 5s] for retries 1 and 2
RETRY_BACKOFF_SECONDS = [2, 5]

# File to save products with low completeness scores for manual review
FAILED_PRODUCTS_FILE = "failed_products.json"

# Maximum HTML length to send to AI (characters)
# Larger = more context but more tokens/cost and higher timeout risk
# Smaller = less context but cheaper/faster and more reliable
# For product detail pages, balance between completeness and API reliability
MAX_HTML_LENGTH_FOR_AI = 40000  # 40k characters (reduced from 50k to prevent timeouts)

# Maximum text content length for product detail extraction (characters)
# Increased significantly to preserve all product details
MAX_TEXT_CONTENT_LENGTH = 50000  # 50k characters (for detail pages - much more content)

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

# Use HTML for product detail pages (preserves all data attributes)
# HTML preserves data-price, data-colour, data-size, data-image, etc.
# Text extraction loses these critical product attributes
USE_HTML_FOR_PRODUCT_DETAILS = True  # Recommended: True to preserve all product data

# ============================================================================
# HTML FILTERING STRATEGY
# ============================================================================

# Listing pages: aggressive filtering (goal: find product links cheaply)
LISTING_HTML_MAX_LENGTH = 20000
LISTING_USE_TEXT_EXTRACTION = True
LISTING_STRIP_ATTRIBUTES = True

# Detail pages: conservative filtering (goal: keep all product data)
# Uses intelligent 3-tier priority system instead of hard limits
DETAIL_HTML_MAX_LENGTH = 50000  # Soft limit, will use 3-tier priority system
DETAIL_USE_TEXT_EXTRACTION = False  # NEVER convert to text for details
DETAIL_PRESERVE_ATTRIBUTES = [
    'data-*',  # data-price, data-sku, data-stock, etc. (wildcard - preserve ALL data-*)
    'itemtype', 'itemprop', 'itemscope',  # schema.org
    'content', 'property',  # meta tags
    'src', 'srcset', 'data-src', 'alt',  # images
    'href', 'data-href',  # links
    'value', 'data-value',  # form inputs
    'class', 'id'  # for semantic meaning
]
DETAIL_KEEP_TAGS = [
    'div', 'section', 'article',  # containers
    'h1', 'h2', 'h3', 'h4', 'span', 'p',  # text content
    'img', 'picture', 'source',  # images
    'meta', 'link',  # metadata
    'table', 'tr', 'td', 'th',  # specs often in tables
    'ul', 'ol', 'li',  # lists
    'select', 'option', 'input', 'button',  # variant pickers
    'script[type="application/ld+json"]'  # structured data
]

# ============================================================================
# TOKEN OPTIMIZATION
# ============================================================================

# Maximum tokens per request (rough estimate: 1 token ≈ 4 characters)
MAX_TOKENS_PER_REQUEST = 30000

# Use two-pass strategy for very large pages
# Pass 1: Critical sections only, Pass 2: Secondary sections if Pass 1 completeness < 70%
USE_TWO_PASS_FOR_LARGE_PAGES = True

# ============================================================================
# SITE STRUCTURE ANALYSIS
# ============================================================================

# Enable automatic site structure analysis to detect patterns and improve extraction
ANALYZE_SITE_STRUCTURE = True

# Cache file for site hints (per domain)
SITE_HINTS_CACHE_FILE = "site_hints_cache.json"

# ============================================================================
# EDGE CASE HANDLING
# ============================================================================

# Extract product data from JavaScript variables (window.productData, etc.)
EXTRACT_JS_PRODUCT_DATA = True

# Expand image galleries before extraction (experimental, can be slow)
EXPAND_IMAGE_GALLERIES = False

# Wait time for JavaScript to render after page load (seconds)
WAIT_FOR_JS_RENDER = 3

# Detect and handle geo-restrictions / regional variants
DETECT_GEO_RESTRICTIONS = True

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

# Output file name for scraped products
OUTPUT_FILE = "products.json"

# ============================================================================
# DEBUG MODE
# ============================================================================

# Enable comprehensive debug mode for troubleshooting extraction issues
# When True, saves detailed debug information to help diagnose why extraction fails
DEBUG_MODE = True  # Set to True when testing new sites

# Directory for debug output files
DEBUG_OUTPUT_DIR = "debug_output/"

# Debug output options (all require DEBUG_MODE = True)
DEBUG_SAVE_HTML = True  # Save the HTML sent to AI
DEBUG_SAVE_PROMPTS = True  # Save exact prompts sent to Gemini
DEBUG_SAVE_RESPONSES = True  # Save raw AI responses
DEBUG_SAVE_FILTERED_HTML = True  # Save filtered HTML before/after
DEBUG_SAVE_STRUCTURED_DATA = True  # Save extracted schema.org/JSON-LD
DEBUG_VERBOSE_LOGGING = True  # Print detailed logs to console

# Legacy debug setting (kept for backwards compatibility)
DEBUG_HTML = False  # Set to True to enable debug HTML output (deprecated, use DEBUG_MODE instead)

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
# Optimized to capture all available data from HTML efficiently
DETAIL_SCHEMA = {
    # Core product identification
    "product_name": "string - full product title from data-name or h1/h2",
    "sku": "string - product SKU from data-code (e.g., IN-SILVER-PALACIO)",
    "product_id": "string - internal product ID from data-product or data-i",
    "url": "string - product detail page URL",
    
    # Pricing
    "price": "number - base price from data-price (numeric, e.g., 320)",
    "currency": "string - currency code from data-cur (e.g., GBP)",
    "price_display": "string - formatted price with symbol (e.g., £320.00)",
    "tax_info": "string - VAT/tax information (e.g., inc. 20% VAT)",
    
    # Images
    "main_image_url": "string - primary product image from data-product-image",
    "gallery_images": "array of strings - all product image URLs from srcset, data-image, img src",
    
    # Availability
    "availability": "string - stock status (In Stock, Currently unavailable, etc)",
    "stock_count": "number - stock quantity if available from data-stock",
    
    # Product type and category
    "product_type": "string - product type (Infinite, Classic, etc) from data-category or description",
    "category": "string - main category from data-category",
    "categories": "array of strings - all categories/tags",
    "collection": "string - product collection name if applicable",
    
    # Variants - structured data
    "variants": {
        "colors": "array of objects - color variants, each with: name (string), code (string from data-code), image_url (string from data-image), stock (number from data-stock), availability (string)",
        "sizes": "array of objects - size variants, each with: name (string), code (string from data-code), price (number from data-price), currency (string), stock (number), availability (string)"
    },
    
    # Descriptions
    "description": "string - full detailed product description from about/specs tabs",
    "short_description": "string - brief summary from meta description or first paragraph",
    
    # Specifications - structured
    "specifications": {
        "dimensions": "string or object - product dimensions (e.g., 10\" x 10\" x 16\" or {length, width, height})",
        "materials": "string or array - materials used (e.g., vase material, rose type)",
        "weight": "string - product weight if available",
        "rose_count": "string - number of roses if applicable (e.g., Up to 20 Roses)",
        "vase_info": "string - vase description if applicable"
    },
    
    # Features and highlights
    "features": "array of strings - product features (handwritten card, same-day delivery, etc)",
    "highlights": "array of strings - key selling points",
    
    # Reviews and FAQs
    "reviews": {
        "count": "number - review count from data-reviews",
        "average_rating": "number - average rating if available",
        "data": "array - review details if available"
    },
    "faqs_count": "number - FAQ count from data-faqs",
    
    # Shipping and delivery
    "shipping_info": "string - shipping information",
    "delivery_locations": "array of strings - countries/regions where delivery is available",
    "delivery_options": "array of strings - delivery options (same-day, timed delivery, etc)",
    
    # Related products
    "related_products": "array of strings - URLs of related/alternative products",
    
    # Additional metadata
    "tags": "array of strings - product tags/keywords",
    "keywords": "array of strings - SEO keywords from meta keywords",
    "return_policy": "string - return policy information if available",
    "warranty": "string - warranty information if available",
    "additional_info": "object - any other relevant product information"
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
