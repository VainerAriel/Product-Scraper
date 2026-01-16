import asyncio
import json
import os
import re
from urllib.parse import urljoin, urlparse, parse_qs, urlencode, urlunparse
from dotenv import load_dotenv
from playwright.async_api import async_playwright
import google.generativeai as genai
from bs4 import BeautifulSoup, Comment
from typing import List, Dict, Optional, Set

# Load environment variables from .env file
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

class ProductScraper:
    def __init__(self, model_name="models/gemini-2.5-flash", fallback_models=None):
        """
        Initialize scraper with Gemini model (using cheaper flash model)
        
        Args:
            model_name: Primary model to use
            fallback_models: List of fallback models if primary hits quota limits
        """
        # Load fallback models from config if not provided
        if fallback_models is None:
            try:
                import config
                fallback_models = getattr(config, 'GEMINI_FALLBACK_MODELS', [model_name])
            except (ImportError, AttributeError):
                fallback_models = [model_name]
        
        self.fallback_models = fallback_models
        self.current_model_index = 0
        self.model_name = model_name if model_name in fallback_models else fallback_models[0]
        
        try:
            self.model = genai.GenerativeModel(self.model_name)
            print(f"✓ Using model: {self.model_name}")
        except Exception as e:
            print(f"Error initializing model '{self.model_name}': {e}")
            print("\nAvailable models with generateContent support:")
            try:
                for m in genai.list_models():
                    if 'generateContent' in m.supported_generation_methods:
                        print(f"  - {m.name}")
                print("\nTry using one of the model names listed above.")
            except Exception as list_error:
                print(f"Could not list models: {list_error}")
            raise
        
        self.browser = None
        self.context = None
        self.visited_urls: Set[str] = set()  # Track visited URLs to avoid duplicates
        self.scraped_products: Dict[str, Dict] = {}  # Cache scraped products by normalized URL
        self._url_normalization_cache: Dict[str, str] = {}  # Cache normalized URLs
        self._filtered_content_cache: Dict[str, tuple] = {}  # Cache filtered HTML/text by URL
    
    def _is_quota_error(self, error: Exception) -> bool:
        """
        Check if error is a quota/rate limit error that should trigger model fallback
        
        Args:
            error: Exception to check
            
        Returns:
            True if error indicates quota/rate limit exceeded
        """
        error_msg = str(error).lower()
        error_type = type(error).__name__
        
        # Check for quota-related error messages
        quota_keywords = [
            'quota', 'rate limit', '429', 'resource exhausted',
            'daily limit', 'quota exceeded', 'too many requests',
            'per-day quota', 'per-minute quota', 'quota violation'
        ]
        
        # Check error type (Google API uses ResourceExhausted)
        if 'ResourceExhausted' in error_type or 'QuotaExceeded' in error_type:
            return True
        
        # Check error message
        if any(keyword in error_msg for keyword in quota_keywords):
            return True
        
        # Check for HTTP 429 status code
        if '429' in error_msg:
            return True
        
        return False
    
    def _is_model_not_found_error(self, error: Exception) -> bool:
        """
        Check if error is a "model not found" error (404) that should skip to next model
        
        Args:
            error: Exception to check
            
        Returns:
            True if error indicates model not found
        """
        error_msg = str(error).lower()
        error_type = type(error).__name__
        
        # Check for "not found" error type
        if 'NotFound' in error_type:
            return True
        
        # Check error message for 404 or "not found"
        if '404' in error_msg or 'not found' in error_msg:
            return True
        
        return False
    
    def _switch_to_next_model(self) -> bool:
        """
        Switch to the next fallback model
        
        Returns:
            True if successfully switched, False if no more models available
        """
        self.current_model_index += 1
        
        if self.current_model_index >= len(self.fallback_models):
            print("❌ All models exhausted. No more fallback models available.")
            return False
        
        next_model = self.fallback_models[self.current_model_index]
        try:
            self.model = genai.GenerativeModel(next_model)
            self.model_name = next_model
            print(f"🔄 Switched to fallback model: {next_model}")
            return True
        except Exception as e:
            error_msg = str(e).lower()
            # If model doesn't exist (404), skip it and try next
            if '404' in error_msg or 'not found' in error_msg:
                print(f"⚠ Model '{next_model}' not found, skipping to next model...")
                return self._switch_to_next_model()
            else:
                print(f"⚠ Error switching to model '{next_model}': {e}")
                # For other errors, also try next model
                return self._switch_to_next_model()
    
    def normalize_product_url(self, url: str) -> str:
        """
        Normalize product URL to handle variations and avoid duplicates
        Removes tracking parameters, normalizes query strings, etc.
        Uses caching to avoid repeated processing.
        """
        # Check cache first
        if url in self._url_normalization_cache:
            return self._url_normalization_cache[url]
        
        parsed = urlparse(url)
        
        # Keep only essential query parameters (skuId, product ID, etc.)
        query_params = parse_qs(parsed.query)
        essential_params = {}
        
        # Keep important params
        for key in ['skuId', 'sku', 'id', 'productId', 'prodId', 'itemId']:
            if key in query_params:
                essential_params[key] = query_params[key][0]
        
        # Rebuild URL with only essential params
        normalized_query = urlencode(essential_params) if essential_params else ''
        normalized = urlunparse((
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip('/'),  # Remove trailing slash
            parsed.params,
            normalized_query,
            ''  # Remove fragment
        ))
        
        # Cache the result
        self._url_normalization_cache[url] = normalized
        return normalized
    
    def _extract_response_text(self, response) -> str:
        """
        Extract text from Gemini API response, handling different response structures.
        
        Args:
            response: Gemini API response object
            
        Returns:
            Extracted text content
            
        Raises:
            ValueError: If text cannot be extracted
        """
        json_text = None
        try:
            # Try standard .text attribute first (most common)
            if hasattr(response, 'text'):
                json_text = getattr(response, 'text', None)
            
            # Try candidates structure if text didn't work
            if not json_text and hasattr(response, 'candidates'):
                candidates = getattr(response, 'candidates', None)
                if candidates and len(candidates) > 0:
                    candidate = candidates[0]
                    if candidate is not None:
                        if hasattr(candidate, 'content'):
                            content = getattr(candidate, 'content', None)
                            if content is not None:
                                if hasattr(content, 'parts'):
                                    parts = getattr(content, 'parts', None)
                                    if parts:
                                        json_text = ''.join([getattr(part, 'text', '') for part in parts if hasattr(part, 'text')])
                                elif hasattr(content, 'text'):
                                    json_text = getattr(content, 'text', None)
                                else:
                                    json_text = str(content)
                        elif hasattr(candidate, 'text'):
                            json_text = getattr(candidate, 'text', None)
                        else:
                            json_text = str(candidate)
            
            # Fallback: try to convert to string
            if not json_text:
                json_text = str(response)
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            raise ValueError(f"Error extracting text from response: {e}\n{error_details}\nResponse type: {type(response)}, Response: {str(response)[:500]}")
        
        if not json_text or not json_text.strip():
            raise ValueError(f"Empty response text from API. Response type: {type(response)}, Response: {str(response)[:200]}")
        
        return json_text.strip()
    
    def _clean_json_text(self, json_text: str, expected_type: str = "array") -> str:
        """
        Clean and extract JSON from text response, handling markdown code blocks and wrappers.
        
        Args:
            json_text: Raw JSON text that may contain markdown or other wrappers
            expected_type: Expected JSON type - "array" or "object"
            
        Returns:
            Cleaned JSON text ready for parsing
        """
        # Remove markdown code blocks if present
        if json_text.startswith("```"):
            json_text = json_text.split("```")[1]
            if json_text.startswith("json"):
                json_text = json_text[4:]
            json_text = json_text.strip()
        
        # Extract JSON based on expected type
        if expected_type == "array" and json_text.startswith("["):
            # Find the end of the array
            bracket_count = 0
            end_idx = -1
            for i, char in enumerate(json_text):
                if char == '[':
                    bracket_count += 1
                elif char == ']':
                    bracket_count -= 1
                    if bracket_count == 0:
                        end_idx = i + 1
                        break
            if end_idx > 0:
                json_text = json_text[:end_idx]
        elif expected_type == "object":
            if json_text.startswith("{"):
                # Find the end of the object
                brace_count = 0
                end_idx = -1
                for i, char in enumerate(json_text):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
                if end_idx > 0:
                    json_text = json_text[:end_idx]
            elif not json_text.startswith("{"):
                # Try to find JSON object in the text
                start_idx = json_text.find('{')
                if start_idx >= 0:
                    json_text = json_text[start_idx:]
                    # Find matching closing brace
                    brace_count = 0
                    end_idx = -1
                    for i, char in enumerate(json_text):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_idx = i + 1
                                break
                    if end_idx > 0:
                        json_text = json_text[:end_idx]
        
        return json_text
    
    def _has_element_content(self, element) -> tuple:
        """
        Check if an element has meaningful content (text, images, links, attributes).
        
        Args:
            element: BeautifulSoup element
            
        Returns:
            Tuple of (has_text, has_images, has_links, has_important_attrs, has_data_attrs)
        """
        has_text = False
        has_images = False
        has_links = False
        has_important_attrs = False
        has_data_attrs = False
        
        try:
            has_text = bool(element.get_text(strip=True))
            has_images = bool(element.find('img'))
            has_links = bool(element.find('a') or element.name == 'a')
            
            # Safely check for attributes
            if hasattr(element, 'attrs') and element.attrs is not None:
                has_important_attrs = bool(element.get('class') or element.get('id'))
                has_data_attrs = any(attr.startswith('data-') for attr in element.attrs.keys())
        except Exception:
            pass
        
        return (has_text, has_images, has_links, has_important_attrs, has_data_attrs)
    
    def _remove_sidebar_and_filters(self, soup: BeautifulSoup) -> None:
        """
        Remove sidebar and filter elements from BeautifulSoup object.
        
        Args:
            soup: BeautifulSoup object to modify in-place
        """
        sidebar_keywords = ['sidebar', 'filter', 'facet', 'nav-filter', 'm-product-sidebar']
        
        # Remove by class
        for element in soup.find_all(class_=re.compile('|'.join(sidebar_keywords), re.I)):
            element.decompose()
        
        # Remove by id
        for element in soup.find_all(id=re.compile('|'.join(sidebar_keywords), re.I)):
            element.decompose()
        
        # Also remove nav, header, footer, aside elements
        for element in soup.find_all(['nav', 'header', 'footer', 'aside']):
            element.decompose()
    
    def _is_sidebar_or_filter(self, element, sidebar_keywords: List[str]) -> bool:
        """
        Check if an element is a sidebar or filter based on classes and id.
        
        Args:
            element: BeautifulSoup element
            sidebar_keywords: List of keywords to check for
            
        Returns:
            True if element is a sidebar/filter
        """
        try:
            classes = ' '.join(element.get('class', [])).lower()
            element_id = (element.get('id') or '').lower()
            return any(keyword in classes or keyword in element_id for keyword in sidebar_keywords)
        except Exception:
            return False
    
    def _compact_schema(self, schema: Dict) -> str:
        """
        Convert schema dictionary to compact string format to save tokens.
        
        Args:
            schema: Schema dictionary with field descriptions
            
        Returns:
            Compact schema string (e.g., "product_name:str,price:num,currency:str")
        """
        compact_parts = []
        type_mapping = {
            'string': 'str',
            'number': 'num',
            'array': 'arr',
            'object': 'obj'
        }
        
        for field, description in schema.items():
            # Extract type from description
            desc_lower = description.lower()
            if 'string' in desc_lower or 'str' in desc_lower:
                field_type = 'str'
            elif 'number' in desc_lower or 'numeric' in desc_lower or 'num' in desc_lower:
                field_type = 'num'
            elif 'array' in desc_lower or 'arr' in desc_lower:
                field_type = 'arr'
            elif 'object' in desc_lower or 'obj' in desc_lower:
                field_type = 'obj'
            else:
                field_type = 'str'  # Default to string
            
            compact_parts.append(f"{field}:{field_type}")
        
        return ",".join(compact_parts)
    
    def _extract_structured_data(self, soup: BeautifulSoup) -> Dict:
        """
        Extract structured data (JSON-LD, microdata, schema.org) from HTML.
        This data is highly accurate and should be preserved.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Dictionary with structured data
        """
        structured_data = {}
        
        # Extract JSON-LD scripts - keep only essential fields
        try:
            for script in soup.find_all('script', type='application/ld+json', limit=3):  # Limit to 3 scripts
                if script.string:
                    try:
                        json_data = json.loads(script.string)
                        # Extract only product-relevant fields to save tokens
                        if isinstance(json_data, dict):
                            compact_data = {}
                            # Keep only essential product fields
                            essential_fields = ['name', 'price', 'image', 'description', 'sku', 'offers', 'brand', 'category', 'categories', 'tags', 'features', 'aggregateRating', 'review']
                            for field in essential_fields:
                                if field in json_data:
                                    compact_data[field] = json_data[field]
                            # If it's a Product type, keep all fields (critical for accuracy)
                            if json_data.get('@type') == 'Product' or 'Product' in str(json_data.get('@type', '')):
                                # Keep all fields for Product type (critical for accuracy)
                                compact_data = json_data
                            if compact_data:
                                # Merge with existing json_ld if present (some sites have multiple Product objects)
                                if 'json_ld' in structured_data:
                                    # Merge fields, prioritizing new data
                                    existing = structured_data['json_ld']
                                    if isinstance(existing, dict) and isinstance(compact_data, dict):
                                        # Merge dictionaries, new values override old
                                        merged = {**existing, **compact_data}
                                        structured_data['json_ld'] = merged
                                    else:
                                        structured_data['json_ld'] = compact_data
                                else:
                                    structured_data['json_ld'] = compact_data
                        elif isinstance(json_data, list):
                            # Process list, keep only first 3 items
                            compact_list = []
                            for item in json_data[:3]:
                                if isinstance(item, dict):
                                    compact_item = {}
                                    essential_fields = ['name', 'price', 'image', 'description', 'sku']
                                    for field in essential_fields:
                                        if field in item:
                                            compact_item[field] = item[field]
                                    if compact_item:
                                        compact_list.append(compact_item)
                            if compact_list:
                                structured_data['json_ld'] = compact_list
                    except json.JSONDecodeError:
                        pass
        except Exception:
            pass
        
        # Extract microdata - compact format
        try:
            items = soup.find_all(attrs={'itemscope': True}, limit=3)  # Reduced from 5 to 3
            if items:
                microdata = []
                for item in items:
                    item_data = {}
                    item_type = item.get('itemtype', '')
                    if item_type:
                        # Shorten itemtype URL (keep only last part)
                        item_type_short = item_type.split('/')[-1] if '/' in item_type else item_type
                        item_data['t'] = item_type_short  # Use 't' instead of 'type'
                    
                    props = item.find_all(attrs={'itemprop': True}, limit=10)  # Limit props per item
                    for prop in props:
                        prop_name = prop.get('itemprop', '')
                        prop_value = prop.get('content') or prop.get_text(strip=True)
                        # Truncate very long values
                        if prop_value and len(prop_value) > 200:
                            prop_value = prop_value[:197] + "..."
                        if prop_name and prop_value:
                            item_data[prop_name] = prop_value
                    
                    if item_data:
                        microdata.append(item_data)
                
                if microdata:
                    structured_data['md'] = microdata  # Use 'md' instead of 'microdata'
        except Exception:
            pass
        
        return structured_data
    
    def _prioritize_content(self, text_content: str, max_length: int, is_listing: bool = False) -> str:
        """
        Intelligently prioritize content before truncation to ensure critical fields are never lost.
        
        Args:
            text_content: Text content to prioritize
            max_length: Maximum length allowed
            is_listing: Whether this is a listing page (prioritize product cards) or detail page
            
        Returns:
            Prioritized content within length limit
        """
        if len(text_content) <= max_length:
            return text_content
        
        # Split content into lines for analysis
        lines = text_content.split('\n')
        
        # Priority categories
        critical_lines = []  # Headings, prices, images, structured data
        important_lines = []  # Descriptions, specs
        other_lines = []  # Everything else
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Critical content (always keep) - updated for compact prefixes
            if (line.startswith('H:') or  # Headings
                line.startswith('P:') or  # Prices
                line.startswith('IMG:') or  # Images
                line.startswith('D:') or  # Data attributes
                line.startswith('ALT:') or  # Image alt text
                'price' in line_lower and any(char.isdigit() for char in line) or
                line.startswith('$') or
                re.search(r'\$\d+', line)):
                critical_lines.append(line)
            # Important content (keep if space allows)
            elif (line.startswith('L:') or  # Lists
                  len(line) > 50 or  # Substantial content
                  any(keyword in line_lower for keyword in ['description', 'specification', 'feature', 'detail', 'spec', 'info'])):
                important_lines.append(line)
            else:
                other_lines.append(line)
        
        # Build prioritized content
        result_parts = []
        current_length = 0
        
        # First: Add all critical lines
        for line in critical_lines:
            if current_length + len(line) + 1 <= max_length:
                result_parts.append(line)
                current_length += len(line) + 1
            else:
                break
        
        # Second: Add important lines until limit
        for line in important_lines:
            if current_length + len(line) + 1 <= max_length:
                result_parts.append(line)
                current_length += len(line) + 1
            else:
                break
        
        # Third: Add other lines if space remains
        remaining_space = max_length - current_length
        if remaining_space > 100:  # Only if significant space remains
            for line in other_lines:
                if current_length + len(line) + 1 <= max_length:
                    result_parts.append(line)
                    current_length += len(line) + 1
                else:
                    break
        
        result = '\n'.join(result_parts)
        
        # If we still have space, try to add more important content
        if len(result) < max_length * 0.8:  # If we used less than 80% of space
            # Add more important lines
            for line in important_lines:
                if line not in result_parts and current_length + len(line) + 1 <= max_length:
                    result_parts.append(line)
                    current_length += len(line) + 1
        
        return '\n'.join(result_parts)
        
    async def start_browser(self, headless=True):
        """Start Playwright browser"""
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=headless)
        self.context = await self.browser.new_context(
            viewport={'width': 1920, 'height': 1080},
            user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        )
    
    async def close_browser(self):
        """Close browser and cleanup"""
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
    
    async def scrape_page(self, url: str, wait_for_selector: Optional[str] = None) -> str:
        """
        Load a page and return its HTML content
        
        Args:
            url: Page URL to scrape
            wait_for_selector: Optional CSS selector to wait for before extracting
        """
        page = await self.context.new_page()
        
        try:
            print(f"Loading {url}...")
            await page.goto(url, wait_until='networkidle', timeout=30000)
            
            # Wait for specific selector if provided
            if wait_for_selector:
                try:
                    print(f"Waiting for selector: {wait_for_selector}...")
                    await page.wait_for_selector(wait_for_selector, timeout=15000)
                    print("✓ Selector found")
                except Exception as e:
                    print(f"⚠ Selector '{wait_for_selector}' not found within timeout: {e}")
                    print("Continuing with page content anyway...")
            
            # Give page a moment to fully render
            await asyncio.sleep(2)
            
            # Get page content
            html = await page.content()
            return html
            
        finally:
            await page.close()
    
    def filter_html_for_products(self, html: str, return_soup: bool = False) -> str | tuple[str, BeautifulSoup]:
        """
        Aggressively filter HTML to extract only product-related content.
        Removes scripts, styles, navigation, headers, footers, and keeps only main content.
        
        Args:
            html: Raw HTML content
            return_soup: If True, returns tuple of (filtered_html, soup_object) to avoid re-parsing
            
        Returns:
            Filtered HTML containing only product-related sections, or tuple (html, soup) if return_soup=True
        """
        soup = BeautifulSoup(html, 'html.parser')
        original_size = len(html)
        
        # Remove scripts, styles, and comments
        for element in soup(['script', 'style', 'noscript', 'iframe', 'embed', 'object']):
            element.decompose()
        
        # Remove HTML comments
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()
        
        # Remove sidebars, filters, navigation, headers, footers
        self._remove_sidebar_and_filters(soup)
        
        # Try to find product containers using common selectors (prioritize main content)
        # Order matters - try main content areas first, then product-specific selectors
        product_selectors = [
            'main', '[role="main"]', '.main-content', '#main-content',
            '.content', '#content', '.page-content', '#page-content',
            '.products', '.product-list', '.product-grid', '.product-items',
            '#products', '#product-list', '#product-grid',
            '[class*="product-grid"]', '[class*="product-list"]', '[id*="product-grid"]',
            '[class*="catalog"]', '[id*="catalog"]',
            'article', '[class*="listing"]', '[id*="listing"]',
            # More generic selectors last
            '[class*="product"]:not([class*="sidebar"]):not([class*="filter"])',
            '[id*="product"]:not([id*="sidebar"]):not([id*="filter"])',
            '[class*="item"]:not([class*="sidebar"]):not([class*="filter"])',
            '[class*="grid"]:not([class*="sidebar"]):not([class*="filter"])',
        ]
        
        sidebar_keywords = ['sidebar', 'filter', 'facet', 'nav-filter', 'm-product-sidebar']
        product_container = None
        for selector in product_selectors:
            try:
                found = soup.select_one(selector)
                if found:
                    # Exclude if it's a sidebar or filter
                    if self._is_sidebar_or_filter(found, sidebar_keywords):
                        continue
                    
                    # Check if it has meaningful content (not just empty divs)
                    text_content = found.get_text(strip=True)
                    # Check if it has product-like elements (images, links, prices)
                    has_images = bool(found.find_all('img'))
                    has_links = bool(found.find_all('a'))
                    has_price_indicators = bool(re.search(r'\$|price|€|£', text_content, re.I))
                    
                    if len(text_content) > 100 and (has_images or has_links or has_price_indicators):
                        product_container = found
                        print(f"✓ Found product container: {selector}")
                        break
            except Exception:
                continue
        
        # If we found a product container, use only that
        if product_container:
            # Keep the container and its children, but be less aggressive with filtering
            # since we already isolated the product content
            filtered_html = str(product_container)
            # Mark that we found a specific container (less aggressive filtering)
            found_specific_container = True
        else:
            found_specific_container = False
            # Fallback: look for the main content area (usually next to sidebar)
            # Try to find the right column/content area
            body = soup.find('body') or soup
            
            # Look for common main content containers
            main_content = None
            for selector in ['.l-content', '.main', '.content-area', '.page-main', 
                           '[class*="content"]:not([class*="sidebar"])',
                           '[id*="content"]:not([id*="sidebar"])']:
                try:
                    found = body.select_one(selector)
                    if found:
                        if not self._is_sidebar_or_filter(found, sidebar_keywords):
                            text = found.get_text(strip=True)
                            if len(text) > 200:  # Has substantial content
                                main_content = found
                                break
                except:
                    continue
            
            if main_content:
                filtered_html = str(main_content)
            else:
                # Last resort: remove sidebars and filters from body
                self._remove_sidebar_and_filters(body)
                filtered_html = str(body)
        
        # Re-parse to clean up further
        filtered_soup = BeautifulSoup(filtered_html, 'html.parser')
        
        # Remove empty elements and clean attributes in a single pass
        attrs_to_keep_base = ['class', 'id', 'href', 'src', 'alt', 'title', 'data-product-id', 'data-sku', 'data-id', 'data-price', 'data-name']
        elements_to_remove = []
        
        # If we found a specific product container, be less aggressive with filtering
        # Only remove truly empty elements, not elements that might have nested content
        for element in filtered_soup.find_all():
            if element is None:
                continue
            
            # Check if element has content (including nested content)
            has_text, has_images, has_links, has_important_attrs, has_data_attrs = self._has_element_content(element)
            
            # Check for decorative elements
            elem_classes = ' '.join(element.get('class', [])).lower() if element.get('class') else ''
            elem_id = (element.get('id') or '').lower()
            is_decorative = any(keyword in elem_classes or keyword in elem_id 
                              for keyword in ['spacer', 'divider', 'separator', 'clear', 'empty', 'hidden', 'invisible'])
            
            # If we found a specific container, be more lenient - only remove if:
            # 1. It's decorative AND has no content, OR
            # 2. It has absolutely no content (no text, images, links, or meaningful attributes)
            # But keep elements that might have nested content even if they don't have direct text
            if found_specific_container:
                # More lenient: only remove if decorative or completely empty (no children with content either)
                has_children = bool(element.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'span', 'li', 'ul', 'ol', 'img', 'a']))
                if is_decorative and not (has_text or has_images or has_links):
                    elements_to_remove.append(element)
                    continue
                elif not has_text and not has_images and not has_links and not has_important_attrs and not has_data_attrs and not has_children:
                    elements_to_remove.append(element)
                    continue
            else:
                # Original aggressive filtering for general content
                if (not has_text and not has_images and not has_links and not has_important_attrs and not has_data_attrs) or is_decorative:
                    elements_to_remove.append(element)
                    continue
            
            # Clean attributes for elements we're keeping - more aggressive
            if hasattr(element, 'attrs') and element.attrs is not None:
                try:
                    # Keep all data-* attributes as they might contain product information
                    data_attrs = [attr for attr in element.attrs.keys() if attr.startswith('data-')]
                    attrs_to_keep = attrs_to_keep_base + data_attrs
                    attrs_to_remove = [attr for attr in element.attrs if attr not in attrs_to_keep]
                    for attr in attrs_to_remove:
                        try:
                            del element[attr]
                        except Exception:
                            continue
                    
                    # Shorten long class names (keep only first 2-3 classes if many)
                    if 'class' in element.attrs and len(element.attrs['class']) > 3:
                        element.attrs['class'] = element.attrs['class'][:3]
                except Exception:
                    continue
        
        # Remove empty elements
        for element in elements_to_remove:
            try:
                element.decompose()
            except Exception:
                pass
        
        # More aggressive whitespace cleanup
        filtered_html = re.sub(r'\s+', ' ', str(filtered_soup))
        filtered_html = re.sub(r'>\s+<', '><', filtered_html)
        # Remove spaces between tags and text
        filtered_html = re.sub(r'>\s+([^<])', r'>\1', filtered_html)
        filtered_html = re.sub(r'([^>])\s+<', r'\1<', filtered_html)
        # Remove multiple spaces
        filtered_html = re.sub(r' {2,}', ' ', filtered_html)
        
        final_size = len(filtered_html)
        reduction = ((original_size - final_size) / original_size * 100) if original_size > 0 else 0
        print(f"✓ HTML filtered: {original_size:,} → {final_size:,} chars ({reduction:.1f}% reduction)")
        
        if return_soup:
            # Re-parse the final filtered HTML to return soup object
            return filtered_html, BeautifulSoup(filtered_html, 'html.parser')
        return filtered_html
    
    async def extract_products_with_ai(self, html: str, extraction_schema: Dict, max_retries: int = 3, use_text_extraction: bool = True) -> List[Dict]:
        """
        Use Gemini to extract product data from HTML with retry logic
        
        Args:
            html: Raw HTML content
            extraction_schema: Dictionary describing fields to extract
            max_retries: Maximum number of retry attempts for API calls
            use_text_extraction: If True, use text extraction instead of HTML (more token-efficient)
        """
        # Check cache first
        cache_key = f"listing_{hash(html)}"
        if cache_key in self._filtered_content_cache:
            content, structured_data = self._filtered_content_cache[cache_key]
            print("✓ Using cached filtered content")
        else:
            # Aggressively filter HTML to extract only product-related content
            print("Filtering HTML to extract only product content...")
            filtered_html, soup = self.filter_html_for_products(html, return_soup=True)
            
            # Extract structured data (JSON-LD, microdata) - critical for accuracy
            structured_data = self._extract_structured_data(soup)
            
            # Use text extraction for listing pages (much more token-efficient)
            # Check config for text extraction preference (default True)
            try:
                import config
                use_text_extraction_config = getattr(config, 'USE_TEXT_EXTRACTION_FOR_LISTINGS', True)
            except (ImportError, AttributeError):
                use_text_extraction_config = os.getenv("USE_TEXT_EXTRACTION_FOR_LISTINGS", "true").lower() == "true"
            use_text_extraction = use_text_extraction and use_text_extraction_config
            
            if use_text_extraction:
                content = self.extract_text_content(soup=soup)
                content_type = "text"
            else:
                content = filtered_html
                content_type = "HTML"
            
            # Apply smart prioritization to ensure critical fields are never lost
            try:
                import config
                enable_prioritization = getattr(config, 'ENABLE_SMART_PRIORITIZATION', True)
                max_length = getattr(config, 'MAX_HTML_LENGTH_FOR_AI', 20000)
                if use_text_extraction:
                    max_length = getattr(config, 'MAX_TEXT_CONTENT_LENGTH', 15000)
            except (ImportError, AttributeError):
                enable_prioritization = os.getenv("ENABLE_SMART_PRIORITIZATION", "true").lower() == "true"
                max_length = int(os.getenv("MAX_HTML_LENGTH_FOR_AI", "20000"))
                if use_text_extraction:
                    max_length = int(os.getenv("MAX_TEXT_CONTENT_LENGTH", "15000"))
            
            original_length = len(content)
            if len(content) > max_length and enable_prioritization:
                content = self._prioritize_content(content, max_length, is_listing=True)
                print(f"✓ Content prioritized: {original_length:,} → {len(content):,} chars ({content_type})")
            elif len(content) > max_length:
                # Fallback to simple truncation if prioritization disabled
                content = content[:max_length] + "..."
                print(f"⚠ Content truncated: {original_length:,} → {max_length:,} chars ({content_type})")
            else:
                print(f"✓ Content filtered: {original_length:,} chars ({content_type})")
            
            # Cache the result
            self._filtered_content_cache[cache_key] = (content, structured_data)
        
        content, structured_data = self._filtered_content_cache[cache_key]
        
        # Debug: Save filtered content for inspection
        try:
            import config
            debug_html = getattr(config, 'DEBUG_HTML', False)
        except (ImportError, AttributeError):
            debug_html = os.getenv("DEBUG_HTML", "false").lower() == "true"
        
        if debug_html:
            with open("filtered_html_debug.html", "w", encoding="utf-8") as f:
                f.write(content)
            print("  💡 Debug: Saved filtered content to filtered_html_debug.html")
        
        # Use compact schema to save tokens
        compact_schema = self._compact_schema(extraction_schema)
        
        # Build optimized prompt
        structured_data_str = ""
        if structured_data:
            structured_data_str = f"\nStructured data (use if available): {json.dumps(structured_data, separators=(',', ':'))}\n"
        
        prompt = f"""Extract products from {content_type.lower()}. Return JSON array only.

Fields: {compact_schema}
{structured_data_str}Rules:
- Use Structured data FIRST if available (most accurate)
- Extract ALL products from content
- Prices=numbers. Images=absolute URLs
- Description: NO DUPLICATES. If same text appears multiple times, use it ONCE only
- Remove duplicate sentences/paragraphs from descriptions
- null if truly missing

{content_type}:
{content}

JSON only."""

        # Retry logic with exponential backoff
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    wait_time = 2 ** attempt  # Exponential backoff: 2s, 4s, 8s
                    print(f"Retrying (attempt {attempt + 1}/{max_retries}) after {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    print("Sending to Gemini for extraction...")
                
                response = self.model.generate_content(prompt)
                
                # Extract and clean JSON response
                json_text = self._extract_response_text(response)
                raw_response_text = json_text  # Store for debug output
                json_text = self._clean_json_text(json_text, expected_type="array")
                
                products = json.loads(json_text)
                print(f"✓ Extracted {len(products)} products")
                
                # Debug: Show what was extracted
                if len(products) == 0:
                    print("⚠ Warning: No products extracted. Response preview:")
                    print(raw_response_text[:500] + "..." if len(raw_response_text) > 500 else raw_response_text)
                
                return products
                
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON: {e}")
                if 'response' in locals():
                    try:
                        response_text = self._extract_response_text(response)
                        print(f"Response: {response_text[:500]}...")  # Show first 500 chars
                    except Exception:
                        print(f"Response: (could not extract text)")
                if attempt == max_retries - 1:
                    return []
                continue
            except Exception as e:
                error_msg = str(e)
                
                # Check if it's a model not found error - skip to next model
                if self._is_model_not_found_error(e):
                    print(f"⚠ Model '{self.model_name}' not found: {error_msg}")
                    if self._switch_to_next_model():
                        # Retry immediately with new model (don't count as failed attempt)
                        print(f"Retrying with {self.model_name}...")
                        continue
                    else:
                        # No more models, return empty
                        print("❌ All models exhausted. Cannot continue.")
                        return []
                
                # Check if it's a quota/rate limit error - switch model
                if self._is_quota_error(e):
                    print(f"⚠ Quota/rate limit exceeded on {self.model_name}: {error_msg}")
                    if self._switch_to_next_model():
                        # Retry immediately with new model (don't count as failed attempt)
                        print(f"Retrying with {self.model_name}...")
                        continue
                    else:
                        # No more models, return empty
                        print("❌ All models exhausted. Cannot continue.")
                        return []
                
                # Check if it's a timeout error
                if "504" in error_msg or "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                    print(f"⚠ API timeout (attempt {attempt + 1}/{max_retries}): {error_msg}")
                    if attempt == max_retries - 1:
                        print("❌ Max retries reached. Consider reducing HTML size or trying again later.")
                        return []
                    continue
                else:
                    print(f"Error during AI extraction: {e}")
                    if attempt == max_retries - 1:
                        return []
                    continue
        
        return []
    
    async def scrape_products(
        self, 
        url: str, 
        extraction_schema: Dict,
        wait_for_selector: Optional[str] = None
    ) -> List[Dict]:
        """
        Complete workflow: scrape page and extract products
        
        Args:
            url: Product listing page URL
            extraction_schema: Fields to extract for each product
            wait_for_selector: Optional selector to wait for
        """
        html = await self.scrape_page(url, wait_for_selector)
        # Use text extraction for listing pages (more token-efficient)
        try:
            import config
            use_text_extraction = getattr(config, 'USE_TEXT_EXTRACTION_FOR_LISTINGS', True)
        except (ImportError, AttributeError):
            use_text_extraction = os.getenv("USE_TEXT_EXTRACTION_FOR_LISTINGS", "true").lower() == "true"
        products = await self.extract_products_with_ai(html, extraction_schema, use_text_extraction=use_text_extraction)
        return products
    
    async def scrape_multiple_pages(
        self,
        urls: List[str],
        extraction_schema: Dict,
        wait_for_selector: Optional[str] = None
    ) -> List[Dict]:
        """Scrape multiple pages and combine results"""
        all_products = []
        
        for url in urls:
            products = await self.scrape_products(url, extraction_schema, wait_for_selector)
            all_products.extend(products)
            
            # Small delay between pages to be respectful
            await asyncio.sleep(2)
        
        return all_products
    
    async def discover_product_urls(
        self,
        start_url: str,
        max_pages: int = 100,
        wait_for_selector: Optional[str] = None
    ) -> List[str]:
        """
        Crawl listing pages to discover all product URLs
        
        Args:
            start_url: Starting listing page URL
            max_pages: Maximum number of listing pages to crawl
            wait_for_selector: Optional selector to wait for
            
        Returns:
            List of product detail page URLs
        """
        product_urls: Set[str] = set()
        pages_to_visit = [start_url]
        base_domain = f"{urlparse(start_url).scheme}://{urlparse(start_url).netloc}"
        visited_listing_pages: Set[str] = set()
        page_count = 0
        
        print(f"\n🔍 Starting crawl from: {start_url}")
        
        while pages_to_visit and page_count < max_pages:
            current_url = pages_to_visit.pop(0)
            
            if current_url in visited_listing_pages:
                continue
                
            visited_listing_pages.add(current_url)
            page_count += 1
            
            print(f"\n📄 Crawling page {page_count}/{max_pages}: {current_url}")
            
            try:
                html = await self.scrape_page(current_url, wait_for_selector)
                soup = BeautifulSoup(html, 'html.parser')
                
                # Find all product links
                # Look for links that point to product detail pages
                product_link_patterns = [
                    r'/product/',
                    r'/prod',
                    r'/p_',
                    r'/item/',
                    r'/detail/',
                ]
                
                for link in soup.find_all('a', href=True):
                    href = link.get('href', '')
                    full_url = urljoin(base_domain, href)
                    
                    # Check if it's a product link
                    if any(pattern in href.lower() for pattern in product_link_patterns):
                        # Normalize URL to avoid duplicates
                        normalized_url = self.normalize_product_url(full_url)
                        
                        if normalized_url not in product_urls and base_domain in normalized_url:
                            product_urls.add(normalized_url)
                            if len(product_urls) % 10 == 0:  # Print every 10th product
                                print(f"  ✓ Found {len(product_urls)} products so far...")
                    
                    # Check for pagination links (next page)
                    link_text = link.get_text(strip=True).lower()
                    if any(word in link_text for word in ['next', 'more', '>', '→']) and 'page' in href.lower():
                        next_url = urljoin(base_domain, href)
                        if next_url not in visited_listing_pages and base_domain in next_url:
                            pages_to_visit.append(next_url)
                            print(f"  → Found next page: {next_url}")
                
                # Also look for pagination in common patterns
                for pagination_link in soup.find_all(['a', 'button'], class_=re.compile(r'next|pagination|page', re.I)):
                    href = pagination_link.get('href') or ''
                    if href:
                        next_url = urljoin(base_domain, href)
                        if next_url not in visited_listing_pages and base_domain in next_url:
                            pages_to_visit.append(next_url)
                
                await asyncio.sleep(1)  # Be respectful
                
            except Exception as e:
                print(f"  ⚠ Error crawling {current_url}: {e}")
                continue
        
        print(f"\n✓ Discovered {len(product_urls)} unique product URLs")
        return list(product_urls)
    
    def extract_text_content(self, html: str = None, soup: BeautifulSoup = None) -> str:
        """
        Extract only text content from HTML (much more token-efficient)
        Preserves structure with minimal HTML. Can accept either HTML string or BeautifulSoup object.
        
        Args:
            html: Raw HTML content (if soup is not provided)
            soup: BeautifulSoup object (to avoid re-parsing)
            
        Returns:
            Extracted text content with structure hints
        """
        # Use provided soup or parse HTML
        if soup is None:
            if not html:
                return ""
            try:
                soup = BeautifulSoup(html, 'html.parser')
            except Exception:
                return ""
        
        if not soup:
            return ""
        
        # Wrap everything in try-except for safety
        try:
            # Remove scripts, styles, comments (only if not already done)
            if html:  # Only if we just parsed it
                for element in soup(['script', 'style', 'noscript']):
                    if element:
                        element.decompose()
            
            # Extract text with some structure hints - optimized single pass
            text_parts = []
            seen_text = set()  # Track seen text to avoid duplicates
            seen_text_normalized = set()  # Track normalized text for better deduplication (handles mobile/desktop duplicates)
            parent_cache = {}  # Cache parent checks
            
            # Single pass through all elements
            all_elements = soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'span', 'li', 'ul', 'ol', 'img'])
            
            for elem in all_elements:
                if not elem:
                    continue
                
                try:
                    elem_name = elem.name
                    
                    # Headings (highest priority) - compact format
                    if elem_name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                        text = elem.get_text(strip=True)
                        text_normalized = re.sub(r'\s+', ' ', text.lower().strip()) if text else ""
                        if text and text not in seen_text and text_normalized not in seen_text_normalized:
                            text_parts.append(f"H:{text}")  # Compact prefix
                            seen_text.add(text)
                            seen_text_normalized.add(text_normalized)
                    
                    # Images (critical for products) - compact format, truncate long URLs
                    elif elem_name == 'img':
                        src = elem.get('src', '') or elem.get('data-src', '') or elem.get('data-lazy-src', '')
                        alt = elem.get('alt', '')
                        if src:
                            # Truncate very long URLs (keep domain + path, remove query params if too long)
                            if len(src) > 150:
                                try:
                                    parsed = urlparse(src)
                                    src_short = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                                    if len(src_short) > 150:
                                        src_short = src_short[:147] + "..."
                                    src = src_short
                                except:
                                    src = src[:147] + "..."
                            if src not in seen_text:
                                text_parts.append(f"IMG:{src}")  # Compact prefix
                                seen_text.add(src)
                        if alt and alt not in seen_text and len(alt) > 3:
                            # Only add alt if it's meaningful (not just filename)
                            if not alt.endswith(('.jpg', '.png', '.gif', '.webp', '.jpeg')):
                                text_parts.append(f"ALT:{alt}")  # Compact prefix
                                seen_text.add(alt)
                    
                    # Lists (specs, features) - compact format
                    elif elem_name in ['ul', 'ol']:
                        items = []
                        for li in elem.find_all('li', limit=12):  # Reduced from 15 to 12
                            if li:
                                li_text = li.get_text(strip=True)
                                if li_text and len(li_text) > 5 and li_text not in seen_text:
                                    # Truncate very long list items
                                    if len(li_text) > 200:
                                        li_text = li_text[:197] + "..."
                                    items.append(li_text)
                                    seen_text.add(li_text)
                        if items:
                            text_parts.append("L:" + "|".join(items))  # Compact format, no spaces
                    
                    # Paragraphs, divs, spans, list items - more selective
                    elif elem_name in ['p', 'div', 'span', 'li']:
                        text = elem.get_text(strip=True)
                        # Normalize text for better duplicate detection (handles mobile/desktop duplicates)
                        # Remove extra whitespace, lowercase for comparison
                        text_normalized = re.sub(r'\s+', ' ', text.lower().strip())
                        
                        # More aggressive filtering: only substantial, unique content
                        if (len(text) > 20 and  # Increased minimum from 15 to 20
                            text not in ['Home', 'Cart', 'Search', 'Menu', 'Close', 'Login', 'Sign Up', 'Account'] and
                            text not in seen_text and
                            text_normalized not in seen_text_normalized and  # Check normalized version too
                            not text.startswith('http') and  # Skip URLs as text
                            not re.match(r'^[\d\s\-\(\)]+$', text)):  # Skip pure numbers/phone numbers
                            
                            # Check if parent is already included (avoid duplicates)
                            parent = elem.find_parent(['p', 'div', 'article', 'section'])
                            parent_id = id(parent) if parent else None
                            
                            if parent_id not in parent_cache:
                                if parent:
                                    parent_cache[parent_id] = parent.get_text(strip=True)
                                else:
                                    parent_cache[parent_id] = ""
                            
                            parent_text = parent_cache[parent_id]
                            # Only add if text is significantly different from parent (not just a subset)
                            if text not in parent_text or len(text) > len(parent_text) * 0.7:
                                # Don't truncate here - let prioritization handle it to avoid cutting off mid-sentence
                                # Only truncate if extremely long (over 1000 chars) to prevent token bloat
                                if len(text) > 1000:
                                    # Try to truncate at sentence boundary
                                    sentences = re.split(r'([.!?]\s+)', text[:1000])
                                    if len(sentences) > 1:
                                        text = ''.join(sentences[:-1])  # Keep complete sentences
                                    else:
                                        text = text[:997] + "..."
                                text_parts.append(text)
                                seen_text.add(text)
                                seen_text_normalized.add(text_normalized)  # Track normalized version
                
                except Exception:
                    continue
            
            # Get prices (look in full text for completeness) - compact format
            try:
                price_text = soup.get_text()
                prices = re.findall(r'\$[\d,]+\.?\d*', price_text)
                if prices:
                    unique_prices = list(set(prices))[:5]  # Max 5 unique prices
                    price_str = "P:" + "|".join(unique_prices)  # Compact format
                    if price_str not in seen_text:
                        text_parts.append(price_str)
                        seen_text.add(price_str)
            except Exception:
                pass
            
            # Get data attributes (critical structured data) - compact format
            try:
                # More efficient: single find_all with lambda (faster than multiple calls)
                data_attrs = ['data-product-id', 'data-sku', 'data-price', 'data-name']
                data_elems = soup.find_all(lambda tag: any(tag.get(attr) for attr in data_attrs), limit=8)
                
                # Deduplicate by element
                seen_elems = set()
                for elem in data_elems:
                    if not elem or id(elem) in seen_elems:
                        continue
                    seen_elems.add(id(elem))
                    
                    attrs_info = []
                    for attr in ['data-product-id', 'data-sku', 'data-price', 'data-name']:
                        try:
                            val = elem.get(attr)
                            if val:
                                # Use short attribute names
                                short_attr = attr.replace('data-', '').replace('product-', 'p').replace('name', 'n')
                                attrs_info.append(f"{short_attr}={val}")
                        except Exception:
                            continue
                    if attrs_info:
                        data_str = "D:" + "|".join(attrs_info)  # Compact format
                        if data_str not in seen_text:
                            text_parts.append(data_str)
                            seen_text.add(data_str)
            except Exception:
                pass
            
            # Final deduplication pass: remove duplicate paragraphs/text blocks
            # This catches duplicates that might have slipped through (e.g., from different HTML elements)
            deduplicated_parts = []
            seen_normalized = set()
            
            for part in text_parts:
                # Normalize the part for comparison (lowercase, remove extra spaces, punctuation)
                part_normalized = re.sub(r'\s+', ' ', part.strip().lower())
                part_normalized = re.sub(r'[^\w\s]', '', part_normalized)  # Remove punctuation for comparison
                
                # Skip if it's too short
                if len(part.strip()) < 10:
                    continue
                
                # Check if this is a duplicate
                is_duplicate = False
                for seen in seen_normalized:
                    # Check for exact match (after normalization)
                    if part_normalized == seen:
                        is_duplicate = True
                        break
                    # Check if one contains the other (handles partial duplicates)
                    # Only for substantial text (>50 chars) to avoid false positives
                    if len(part_normalized) > 50 and len(seen) > 50:
                        # If one is 80%+ similar to the other, consider it a duplicate
                        similarity = min(len(part_normalized), len(seen)) / max(len(part_normalized), len(seen))
                        if similarity > 0.8:
                            if part_normalized in seen or seen in part_normalized:
                                # If one contains the other, keep the longer one
                                if len(part_normalized) <= len(seen):
                                    is_duplicate = True
                                    break
                                else:
                                    # Remove the shorter one and add the longer
                                    seen_normalized.remove(seen)
                                    # Remove the shorter part from deduplicated_parts
                                    deduplicated_parts = [p for p in deduplicated_parts 
                                                        if re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', p.strip().lower())) != seen]
                
                if not is_duplicate:
                    deduplicated_parts.append(part)
                    seen_normalized.add(part_normalized)
            
            result = "\n".join(deduplicated_parts)
            
            # If we got very little content, fall back to getting all text
            if len(result) < 200:
                try:
                    # Fallback: get all text but clean it up
                    all_text = soup.get_text(separator='\n', strip=True)
                    # Remove excessive whitespace
                    all_text = re.sub(r'\n{3,}', '\n\n', all_text)
                    all_text = re.sub(r' {2,}', ' ', all_text)  # Compress multiple spaces
                    
                    # If we still have text, use it
                    if all_text and len(all_text.strip()) > 0:
                        result = all_text[:15000]  # Limit fallback too
                    # If still empty, try getting text from any remaining elements
                    elif len(result) == 0:
                        # Last resort: get any text from body or main content
                        body = soup.find('body') or soup.find('main') or soup
                        if body:
                            result = body.get_text(separator=' ', strip=True)[:15000]
                except Exception as e:
                    # If all else fails, try to get any text from the soup
                    try:
                        result = str(soup)[:500]  # Last resort: use raw HTML as text
                    except:
                        pass
            
            return result
        except Exception as e:
            # If anything fails, fall back to simple text extraction
            try:
                # Try multiple fallback strategies
                result = soup.get_text(separator='\n', strip=True)
                if result and len(result.strip()) > 0:
                    return result[:15000]
                
                # Try getting text from body/main
                body = soup.find('body') or soup.find('main') or soup
                if body:
                    result = body.get_text(separator=' ', strip=True)
                    if result and len(result.strip()) > 0:
                        return result[:15000]
                
                # Last resort: return a small portion of the HTML as text
                html_str = str(soup)
                if html_str:
                    return html_str[:500]  # Return first 500 chars of HTML
                
                return ""
            except Exception:
                return ""
    
    async def scrape_product_detail(
        self,
        product_url: str,
        detail_schema: Dict,
        wait_for_selector: Optional[str] = None
    ) -> Dict:
        """
        Scrape a single product detail page for comprehensive information (token-efficient)
        
        Args:
            product_url: Product detail page URL
            detail_schema: Schema for detailed product information
            wait_for_selector: Optional selector to wait for
            
        Returns:
            Dictionary with detailed product information
        """
        # Normalize URL for deduplication
        normalized_url = self.normalize_product_url(product_url)
        
        # Check cache first
        if normalized_url in self.scraped_products:
            return self.scraped_products[normalized_url]
        
        if normalized_url in self.visited_urls:
            return {}
        
        self.visited_urls.add(normalized_url)
        
        try:
            html = await self.scrape_page(product_url, wait_for_selector)
            
            # Check content cache
            cache_key = f"detail_{normalized_url}"
            if cache_key in self._filtered_content_cache:
                text_content, structured_data = self._filtered_content_cache[cache_key]
                print("✓ Using cached filtered content")
                # Ensure we have filtered HTML cache for fallback
                self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                if cache_key not in self._filtered_html_cache:
                    # If we don't have cached HTML, we can't fallback - this shouldn't happen
                    # but if it does, we'll need to re-scrape
                    print("⚠ Warning: Cached content but no HTML cache available")
            else:
                # Filter HTML and get soup object (avoid re-parsing)
                filtered_html, soup = self.filter_html_for_products(html, return_soup=True)
                
                # Extract structured data (JSON-LD, microdata) - critical for accuracy
                structured_data = self._extract_structured_data(soup)
                
                # Extract text content using soup (avoid re-parsing)
                text_content = self.extract_text_content(soup=soup)
                
                # Store filtered HTML for fallback if text extraction fails
                self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                self._filtered_html_cache[cache_key] = filtered_html
                
                # Apply smart prioritization to ensure critical fields are never lost
                try:
                    import config
                    enable_prioritization = getattr(config, 'ENABLE_SMART_PRIORITIZATION', True)
                    max_length = getattr(config, 'MAX_TEXT_CONTENT_LENGTH', 15000)
                except (ImportError, AttributeError):
                    enable_prioritization = os.getenv("ENABLE_SMART_PRIORITIZATION", "true").lower() == "true"
                    max_length = int(os.getenv("MAX_TEXT_CONTENT_LENGTH", "15000"))
                original_length = len(text_content)
                if len(text_content) > max_length and enable_prioritization:
                    text_content = self._prioritize_content(text_content, max_length, is_listing=False)
                    print(f"✓ Content prioritized: {original_length:,} → {len(text_content):,} chars")
                elif len(text_content) > max_length:
                    # Fallback to simple truncation if prioritization disabled
                    text_content = text_content[:max_length] + "..."
                    print(f"⚠ Content truncated: {original_length:,} → {max_length:,} chars")
                else:
                    print(f"✓ Content extracted: {original_length:,} chars")
                
                # Cache the result
                self._filtered_content_cache[cache_key] = (text_content, structured_data)
            
            text_content, structured_data = self._filtered_content_cache[cache_key]
            
            # If text extraction returned empty, fallback to filtered HTML
            if not text_content or len(text_content.strip()) == 0:
                print("⚠ Text extraction returned empty, using filtered HTML as fallback")
                # Get filtered HTML from cache if available
                self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                if cache_key in self._filtered_html_cache:
                    text_content = self._filtered_html_cache[cache_key][:15000]
                elif 'html' in locals():
                    # Re-filter to get HTML as last resort (only if html is available)
                    filtered_html, _ = self.filter_html_for_products(html, return_soup=False)
                    text_content = filtered_html[:15000]
                else:
                    # No HTML available - this is a problem, but we'll try with empty content
                    print("⚠ Warning: No HTML available for fallback, using empty content")
                    text_content = "No content available"
            
            # Use compact schema to save tokens
            compact_schema = self._compact_schema(detail_schema)
            
            # Build optimized prompt with structured data - compact format
            structured_data_str = ""
            if structured_data:
                # Use compact JSON (no spaces, minimal formatting)
                structured_data_str = f"\nStructured:{json.dumps(structured_data, separators=(',', ':'), ensure_ascii=False)}\n"
            
            # More concise prompt to save tokens - emphasize using structured data
            prompt = f"""Extract product. JSON only.

Fields:{compact_schema}
{structured_data_str}Rules:
- Use Structured data FIRST if available (most accurate)
- Extract ALL fields from content
- Price/currency: Extract from Structured data or content
- Description: Full text, NO DUPLICATES. If same text appears multiple times, use it ONCE only
- Categories/tags/features: Extract from Structured data or content
- Remove duplicate sentences/paragraphs from description
- null if truly missing

Content:
{text_content}

JSON only."""
            
            # Retry with model fallback if quota exceeded
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = self.model.generate_content(prompt)
                    
                    # Check if response is valid
                    if not response:
                        raise ValueError("No response from API")
                    
                    # Extract and clean JSON response
                    json_text = self._extract_response_text(response)
                    json_text = self._clean_json_text(json_text, expected_type="object")
                    
                    # Parse JSON
                    try:
                        product_detail = json.loads(json_text)
                    except json.JSONDecodeError as json_err:
                        raise ValueError(f"Failed to parse JSON: {json_err}. Response: {json_text[:200]}")
                    
                    # Ensure it's a dictionary (handle None case)
                    if product_detail is None:
                        raise ValueError("AI returned None - no product data extracted")
                    
                    if not isinstance(product_detail, dict):
                        raise ValueError(f"Expected dict but got {type(product_detail)}")
                    
                    product_detail['url'] = normalized_url  # Use normalized URL
                    break  # Success, exit retry loop
                    
                except Exception as e:
                    error_msg = str(e)
                    
                    # Check if it's a quota/rate limit error - switch model
                    if self._is_quota_error(e):
                        print(f"⚠ Quota/rate limit exceeded on {self.model_name}: {error_msg}")
                        if self._switch_to_next_model():
                            # Retry immediately with new model (don't count as failed attempt)
                            print(f"Retrying with {self.model_name}...")
                            continue
                        else:
                            # No more models, raise error
                            raise ValueError("All models exhausted. Cannot continue.")
                    
                    # For other errors, retry with backoff
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(f"⚠ Error (attempt {attempt + 1}/{max_retries}): {error_msg}")
                        print(f"Retrying after {wait_time}s...")
                        await asyncio.sleep(wait_time)
                    else:
                        # Last attempt failed
                        raise
            
            # Cache the result
            self.scraped_products[normalized_url] = product_detail
            
            return product_detail
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            error_traceback = traceback.format_exc()
            print(f"  ⚠ Error scraping {product_url}: {error_msg}")
            print(f"    Full traceback:\n{error_traceback}")
            error_result = {'url': normalized_url, 'error': error_msg}
            # Don't cache errors, but mark as visited
            return error_result
    
    async def scrape_all_products_with_details(
        self,
        start_url: str,
        listing_schema: Dict,
        detail_schema: Dict,
        max_listing_pages: int = 100,
        max_concurrent_products: int = 5,
        wait_for_selector: Optional[str] = None,
        max_products: Optional[int] = None
    ) -> List[Dict]:
        """
        Complete workflow: discover all products and scrape their detail pages
        
        Args:
            start_url: Starting listing page URL
            listing_schema: Schema for product listing extraction
            detail_schema: Schema for product detail extraction
            max_listing_pages: Maximum listing pages to crawl
            max_concurrent_products: Number of product pages to scrape concurrently
            wait_for_selector: Optional selector to wait for
            
        Returns:
            List of products with detailed information
        """
        # Step 1: Discover all product URLs
        product_urls = await self.discover_product_urls(
            start_url,
            max_pages=max_listing_pages,
            wait_for_selector=wait_for_selector
        )
        
        if not product_urls:
            print("⚠ No product URLs found. Trying to extract from listing page...")
            # Fallback: extract from listing page
            products = await self.scrape_products(start_url, listing_schema, wait_for_selector)
            product_urls = [self.normalize_product_url(p.get('url')) for p in products if p.get('url')]
            product_urls = list(set(product_urls))  # Remove duplicates
        
        if not product_urls:
            print("❌ No product URLs to scrape")
            return []
        
        # Remove duplicates using normalized URLs
        unique_urls = list(set(product_urls))
        if len(unique_urls) < len(product_urls):
            print(f"✓ Removed {len(product_urls) - len(unique_urls)} duplicate URLs")
        product_urls = unique_urls
        
        # Step 2: Scrape product detail pages (with concurrency control)
        print(f"\n📦 Scraping {len(product_urls)} unique product detail pages...")
        all_products = []
        
        # Process in batches to control concurrency
        total_batches = (len(product_urls) + max_concurrent_products - 1) // max_concurrent_products
        for i in range(0, len(product_urls), max_concurrent_products):
            # Check if we've reached the limit (if max_products is set)
            if max_products and len(all_products) >= max_products:
                print(f"\n✓ Reached product limit ({max_products}), stopping...")
                break
            
            batch = product_urls[i:i + max_concurrent_products]
            batch_num = i//max_concurrent_products + 1
            remaining = max_products - len(all_products) if max_products else None
            limit_info = f" (limit: {max_products})" if max_products else ""
            print(f"\n  Processing batch {batch_num}/{total_batches} ({len(batch)} products, {len(all_products)}/{len(product_urls)} total{limit_info})...")
            
            tasks = [self.scrape_product_detail(url, detail_schema, wait_for_selector) for url in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Pre-normalize all existing product URLs once per batch for efficient comparison
            existing_normalized_urls = {self.normalize_product_url(p.get('url', '')) for p in all_products if p.get('url')}
            
            for result in batch_results:
                # Check if we've reached the limit
                if max_products and len(all_products) >= max_products:
                    break
                    
                if isinstance(result, Exception):
                    print(f"    ⚠ Error: {result}")
                elif result and isinstance(result, dict):
                    # Skip if it's just an error entry without product data
                    if 'error' in result and len(result) <= 2:  # Only has url and error, no product data
                        print(f"    ⊘ Skipped error entry: {result.get('url', 'Unknown')}")
                        continue
                    
                    # Check if result has a URL
                    if result.get('url'):
                        # Double-check for duplicates (use normalized URLs from cache)
                        normalized = self.normalize_product_url(result['url'])
                        
                        if normalized not in existing_normalized_urls:
                            all_products.append(result)
                            existing_normalized_urls.add(normalized)  # Update set for next iteration
                            # Handle None values properly - get() only uses default if key is missing, not if value is None
                            name = result.get('product_name') or result.get('url') or 'Unknown'
                            limit_status = f"/{max_products}" if max_products else ""
                            print(f"    ✓ [{len(all_products)}{limit_status}/{len(product_urls)}] {name[:50]}")
                        else:
                            print(f"    ⊘ Duplicate skipped: {normalized}")
                    else:
                        print(f"    ⚠ Result missing URL: {result}")
                elif result:
                    # Log unexpected result type
                    print(f"    ⚠ Unexpected result type: {type(result)}, value: {str(result)[:100]}")
            
            # Check if we've reached the limit before continuing
            if max_products and len(all_products) >= max_products:
                break
            
            # Rate limiting between batches
            if i + max_concurrent_products < len(product_urls):
                await asyncio.sleep(1)  # Reduced delay for efficiency
        
        print(f"\n✓ Completed scraping {len(all_products)} unique products with details")
        return all_products


# Example usage
async def main():
    # Import configuration
    try:
        import config
    except ImportError:
        print("⚠ Warning: config.py not found. Using default values.")
        # Fallback defaults if config.py doesn't exist
        class Config:
            GEMINI_MODEL = "models/gemini-2.5-flash"
            BROWSER_HEADLESS = True
            START_URL = "https://www.raymondsflowershop.com"
            WAIT_FOR_SELECTOR = None
            MAX_LISTING_PAGES = 2
            MAX_CONCURRENT_PRODUCTS = 5
            MAX_PRODUCTS_TO_SCRAPE = 5
            MAX_HTML_LENGTH_FOR_AI = 20000
            MAX_TEXT_CONTENT_LENGTH = 15000
            ENABLE_SMART_PRIORITIZATION = True
            USE_TEXT_EXTRACTION_FOR_LISTINGS = True
            PRIORITIZE_CRITICAL_FIELDS = True
            OUTPUT_FILE = "products.json"
            SCRAPING_MODE = "full"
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
        config = Config()
    
    # Create scraper instance
    # Initialize scraper with fallback models from config
    fallback_models = getattr(config, 'GEMINI_FALLBACK_MODELS', [config.GEMINI_MODEL])
    scraper = ProductScraper(model_name=config.GEMINI_MODEL, fallback_models=fallback_models)
    
    try:
        # Start browser
        await scraper.start_browser(headless=config.BROWSER_HEADLESS)
        
        # Choose scraping mode based on config
        if config.SCRAPING_MODE == "listing_only":
            # Option: Just scrape listing pages (faster but less detailed)
            print("=" * 60)
            print("🚀 Starting listing page scrape")
            print("=" * 60)
            
            products = await scraper.scrape_products(
                url=config.START_URL,
                extraction_schema=config.LISTING_SCHEMA,
                wait_for_selector=config.WAIT_FOR_SELECTOR
            )
        else:
            # Option: Comprehensive crawl with detail extraction (RECOMMENDED)
            print("=" * 60)
            print("🚀 Starting comprehensive product crawl with detail extraction")
            print("=" * 60)
            
            # Get max products limit (None means unlimited)
            max_products = getattr(config, 'MAX_PRODUCTS_TO_SCRAPE', None)
            if max_products == 0:
                max_products = None  # Treat 0 as unlimited
            
            products = await scraper.scrape_all_products_with_details(
                start_url=config.START_URL,
                listing_schema=config.LISTING_SCHEMA,
                detail_schema=config.DETAIL_SCHEMA,
                max_listing_pages=config.MAX_LISTING_PAGES,
                max_concurrent_products=config.MAX_CONCURRENT_PRODUCTS,
                wait_for_selector=config.WAIT_FOR_SELECTOR,
                max_products=max_products
            )
        
        # Save to JSON file
        with open(config.OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(products, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'=' * 60}")
        print(f"✓ Successfully scraped {len(products)} products with full details")
        print(f"✓ Saved to {config.OUTPUT_FILE}")
        print(f"{'=' * 60}")
        
    finally:
        # Always close browser
        await scraper.close_browser()


if __name__ == "__main__":
    asyncio.run(main())