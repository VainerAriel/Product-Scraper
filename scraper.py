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
    
    def _extract_total_product_count(self, soup: BeautifulSoup) -> Optional[int]:
        """
        Try to extract total product count from page (e.g., "Showing 1-20 of 150 products").
        
        Returns:
            Total product count if found, None otherwise
        """
        page_text = soup.get_text()
        
        # Look for common patterns
        patterns = [
            r'(\d+)\s+products?',  # "150 products"
            r'showing\s+\d+\s+of\s+(\d+)',  # "Showing 20 of 150"
            r'\d+\s*-\s*\d+\s+of\s+(\d+)',  # "1-20 of 150"
            r'(\d+)\s+items?',  # "150 items"
            r'total[:\s]+(\d+)',  # "Total: 150"
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, page_text, re.I)
            if matches:
                # Get the largest number (likely the total)
                numbers = [int(m) for m in matches if m.isdigit()]
                if numbers:
                    return max(numbers)
        
        return None
    
    def _check_completeness(self, soup: BeautifulSoup, current_url: str) -> Optional[str]:
        """
        Check if we've found all products by looking for completeness indicators.
        
        Returns:
            String with completeness information, or None if unclear
        """
        indicators = []
        
        # 1. Check for "last page" indicators
        page_text = soup.get_text().lower()
        
        # Look for product count displays: "Showing X of Y", "X-Y of Z products", etc.
        count_patterns = [
            r'showing\s+(\d+)\s+of\s+(\d+)',
            r'(\d+)\s*-\s*(\d+)\s+of\s+(\d+)',
            r'(\d+)\s+of\s+(\d+)\s+products?',
            r'(\d+)\s+/\s+(\d+)\s+products?',
            r'page\s+\d+\s+of\s+(\d+)',
        ]
        
        for pattern in count_patterns:
            matches = re.findall(pattern, page_text, re.I)
            if matches:
                # Extract numbers
                if isinstance(matches[0], tuple):
                    nums = [int(n) for n in matches[0] if n.isdigit()]
                    if len(nums) >= 2:
                        shown = nums[0]
                        total = nums[-1]
                        if shown == total:
                            indicators.append(f"All {total} products shown on this page")
                        else:
                            indicators.append(f"Showing {shown} of {total} products")
        
        # 2. Check for "last page" or "no more" indicators in pagination
        pagination_text = ' '.join([elem.get_text().lower() for elem in 
                                   soup.find_all(['a', 'span', 'button'], 
                                                class_=re.compile(r'pagination|page|last', re.I))])
        
        if any(phrase in pagination_text for phrase in ['last page', 'no more', 'end of', 'final page']):
            indicators.append("Last page indicator found")
        
        # 3. Check if there's a "next" button that's disabled
        next_buttons = soup.find_all(['a', 'button'], 
                                    string=re.compile(r'next|more|→', re.I),
                                    class_=re.compile(r'disabled|inactive|current', re.I))
        if next_buttons:
            indicators.append("Next button is disabled (likely last page)")
        
        # 4. Check for highest page number in pagination
        page_numbers = []
        for link in soup.find_all('a', href=True):
            href = link.get('href', '')
            # Extract page numbers from URLs
            page_match = re.search(r'[?&]page=(\d+)|/page/(\d+)', href, re.I)
            if page_match:
                page_num = int(page_match.group(1) or page_match.group(2))
                page_numbers.append(page_num)
            # Also check link text for page numbers
            link_text = link.get_text(strip=True)
            if link_text.isdigit() and int(link_text) > 0:
                page_numbers.append(int(link_text))
        
        if page_numbers:
            max_page = max(page_numbers)
            # Check if current URL contains this max page number
            current_page_match = re.search(r'[?&]page=(\d+)|/page/(\d+)', current_url, re.I)
            if current_page_match:
                current_page = int(current_page_match.group(1) or current_page_match.group(2))
                if current_page >= max_page:
                    indicators.append(f"On last page ({current_page}/{max_page})")
        
        # 5. Check for empty product containers (might indicate end)
        product_containers = soup.find_all(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})
        if len(product_containers) == 0 and 'product' in page_text.lower():
            # Page mentions products but has none - might be past the last page
            indicators.append("No products found (possible end of catalog)")
        
        if indicators:
            return "; ".join(indicators)
        return None
    
    def normalize_listing_url(self, url: str) -> str:
        """
        Normalize listing/pagination URL while preserving page parameters
        Removes tracking parameters but keeps pagination params (page, p, etc.)
        """
        parsed = urlparse(url)
        
        # Keep pagination and essential query parameters
        query_params = parse_qs(parsed.query)
        essential_params = {}
        
        # Keep pagination params
        for key in ['page', 'p', 'offset', 'limit', 'per_page']:
            if key in query_params:
                essential_params[key] = query_params[key][0]
        
        # Rebuild URL with pagination params
        normalized_query = urlencode(essential_params) if essential_params else ''
        normalized = urlunparse((
            parsed.scheme,
            parsed.netloc,
            parsed.path.rstrip('/'),  # Remove trailing slash
            parsed.params,
            normalized_query,
            ''  # Remove fragment
        ))
        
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
    
    def _compact_schema(self, schema: Dict, prefix: str = "") -> str:
        """
        Convert schema dictionary to compact string format to save tokens.
        Handles nested dictionaries recursively.
        
        Args:
            schema: Schema dictionary with field descriptions
            prefix: Prefix for nested fields (e.g., "variants.")
            
        Returns:
            Compact schema string (e.g., "product_name:str,price:num,variants.colors:arr")
        """
        compact_parts = []
        
        for field, description in schema.items():
            field_name = f"{prefix}{field}" if prefix else field
            
            # Handle nested dictionaries (e.g., variants, specifications)
            if isinstance(description, dict):
                # Recursively process nested schema
                nested_schema = self._compact_schema(description, prefix=f"{field_name}.")
                compact_parts.append(nested_schema)
            else:
                # Extract type from description string
                if isinstance(description, str):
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
                else:
                    # Fallback for non-string descriptions
                    field_type = 'obj'
                
                compact_parts.append(f"{field_name}:{field_type}")
        
        return ",".join(compact_parts)
    
    def _fix_nested_fields(self, data: Dict) -> Dict:
        """
        Fix flat fields with dots (e.g., "variants.colors") and convert to nested objects.
        
        Args:
            data: Dictionary that may have flat fields with dots
            
        Returns:
            Dictionary with proper nested structure
        """
        fixed = {}
        variants_colors = []
        variants_sizes = []
        specifications = {}
        reviews = {}
        
        for key, value in data.items():
            if key.startswith('variants.colors'):
                # Handle variants.colors
                if value is not None:
                    if isinstance(value, list):
                        variants_colors = value
                    elif isinstance(value, dict) and 'colors' in value:
                        colors_val = value['colors']
                        if colors_val is not None and isinstance(colors_val, list):
                            variants_colors = colors_val
            elif key.startswith('variants.sizes'):
                # Handle variants.sizes
                if value is not None:
                    if isinstance(value, list):
                        variants_sizes = value
                    elif isinstance(value, dict) and 'sizes' in value:
                        sizes_val = value['sizes']
                        if sizes_val is not None and isinstance(sizes_val, list):
                            variants_sizes = sizes_val
            elif key.startswith('specifications.'):
                # Handle specifications.*
                spec_key = key.replace('specifications.', '')
                if value is not None:
                    specifications[spec_key] = value
            elif key.startswith('reviews.'):
                # Handle reviews.*
                review_key = key.replace('reviews.', '')
                if value is not None:
                    reviews[review_key] = value
            else:
                # Regular field - keep as is
                if key not in ['variants', 'specifications', 'reviews'] or value is not None:
                    fixed[key] = value
        
        # Build nested structures if we found flat fields
        if variants_colors or variants_sizes or 'variants' not in fixed:
            if 'variants' not in fixed or not isinstance(fixed.get('variants'), dict):
                fixed['variants'] = {}
            if variants_colors:
                fixed['variants']['colors'] = variants_colors
            elif 'colors' not in fixed['variants']:
                # Ensure colors exists as empty list if not set
                fixed['variants']['colors'] = []
            if variants_sizes:
                fixed['variants']['sizes'] = variants_sizes
            elif 'sizes' not in fixed['variants']:
                # Ensure sizes exists as empty list if not set
                fixed['variants']['sizes'] = []
        
        if specifications and ('specifications' not in fixed or not isinstance(fixed.get('specifications'), dict)):
            fixed['specifications'] = specifications
        
        if reviews and ('reviews' not in fixed or not isinstance(fixed.get('reviews'), dict)):
            fixed['reviews'] = reviews
        
        # Also fix color object field names (color_name -> name, color_code -> code)
        if 'variants' in fixed and isinstance(fixed['variants'], dict):
            if 'colors' in fixed['variants'] and fixed['variants']['colors'] is not None:
                colors = fixed['variants']['colors']
                if isinstance(colors, list):
                    for color in colors:
                        if isinstance(color, dict):
                            if 'color_name' in color:
                                color['name'] = color.pop('color_name')
                            if 'color_code' in color:
                                color['code'] = color.pop('color_code')
            # Also fix sizes if they exist
            if 'sizes' in fixed['variants'] and fixed['variants']['sizes'] is not None:
                sizes = fixed['variants']['sizes']
                if isinstance(sizes, list):
                    for size in sizes:
                        if isinstance(size, dict):
                            # Standardize size field names if needed
                            if 'size_name' in size:
                                size['name'] = size.pop('size_name')
                            if 'size_code' in size:
                                size['code'] = size.pop('size_code')
        
        return fixed
    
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
    
    def _smart_truncate_html(self, html: str, max_length: int) -> str:
        """
        Intelligently truncate HTML while preserving structure.
        Prioritizes keeping the beginning (most important product info) and truncates at tag boundaries.
        More aggressive truncation to prevent API timeouts.
        
        Args:
            html: HTML content to truncate
            max_length: Maximum length allowed
            
        Returns:
            Truncated HTML that preserves structure
        """
        if len(html) <= max_length:
            return html
        
        # Strategy: Keep the beginning (most important product info is usually at the start)
        # Try to truncate at a closing tag boundary to preserve HTML structure
        # Use a wider search range to find better cut points
        
        # First, try to find a good truncation point near max_length
        # Look for closing tags within a reasonable range (wider range for better matches)
        search_start = max(0, max_length - 1000)  # Look back up to 1000 chars
        search_end = min(len(html), max_length + 500)  # Look forward up to 500 chars
        
        best_cut = max_length
        best_score = 0
        
        # Priority order for good cut points:
        # 1. Closing tags of important sections (</section>, </div> with id/class)
        # 2. Any closing tag (</div>, </section>, </p>, etc.)
        # 3. End of attributes (>)
        
        # Look for closing tags (</div>, </section>, </p>, etc.) near the target length
        for i in range(search_start, search_end):
            if i >= len(html):
                break
            
            # Check if we're at a closing tag boundary
            if html[i:i+2] == '</':
                # Find the end of this tag
                tag_end = html.find('>', i)
                if tag_end != -1:
                    # Check what type of tag it is (prefer section/div endings)
                    tag_content = html[i:tag_end+1]
                    score = 100
                    
                    # Prefer important section endings
                    if '</section>' in tag_content or '</div>' in tag_content:
                        score = 200
                    elif '</p>' in tag_content or '</article>' in tag_content:
                        score = 150
                    
                    # Prefer cuts closer to max_length
                    distance = abs(i - max_length)
                    score = score - (distance // 10)  # Reduce score based on distance
                    
                    if score > best_score:
                        best_score = score
                        best_cut = tag_end + 1
        
        # If we found a good cut point, use it
        if best_cut > search_start and best_cut < len(html):
            truncated = html[:best_cut]
            # Add a note that content was truncated
            if not truncated.rstrip().endswith('</'):
                truncated += '<!-- Content truncated for token efficiency -->'
            return truncated
        
        # Fallback: just cut at max_length (but try to avoid cutting in the middle of a tag)
        # Look backwards for the last '>' to ensure we're not in the middle of a tag
        for i in range(max_length, max(0, max_length - 500), -1):
            if html[i] == '>':
                return html[:i+1] + '<!-- Content truncated for token efficiency -->'
        
        # Last resort: just cut at max_length
        return html[:max_length] + '<!-- Content truncated -->'
        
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
            # Get timeout from config or use default
            try:
                import config
                timeout = getattr(config, 'PAGE_LOAD_TIMEOUT', 60000)  # Default 60s
            except (ImportError, AttributeError):
                timeout = int(os.getenv("PAGE_LOAD_TIMEOUT", "60000"))  # Default 60s
            
            # Try networkidle first (most complete), fallback to domcontentloaded if timeout
            try:
                await page.goto(url, wait_until='networkidle', timeout=timeout)
            except Exception as networkidle_error:
                # If networkidle times out, try domcontentloaded (faster, less complete but often sufficient)
                if 'timeout' in str(networkidle_error).lower() or 'TimeoutError' in str(type(networkidle_error)):
                    print(f"⚠ networkidle timeout, trying domcontentloaded (faster)...")
                    try:
                        await page.goto(url, wait_until='domcontentloaded', timeout=30000)  # 30s for fallback
                        print("✓ Page loaded (domcontentloaded)")
                    except Exception as dom_error:
                        # If domcontentloaded also fails, try load event (fastest)
                        print(f"⚠ domcontentloaded also timed out, trying load event...")
                        await page.goto(url, wait_until='load', timeout=20000)  # 20s for final fallback
                        print("✓ Page loaded (load event)")
                else:
                    raise  # Re-raise if it's not a timeout error
            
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
    
    def filter_html_for_product_detail(self, html: str, return_soup: bool = False) -> str | tuple[str, BeautifulSoup]:
        """
        Filter HTML for product detail pages - preserves ALL product-related content.
        Much less aggressive than listing page filter - keeps descriptions, specs, reviews, FAQs, etc.
        
        Args:
            html: Raw HTML content
            return_soup: If True, returns tuple of (filtered_html, soup_object) to avoid re-parsing
            
        Returns:
            Filtered HTML containing all product-related sections, or tuple (html, soup) if return_soup=True
        """
        soup = BeautifulSoup(html, 'html.parser')
        original_size = len(html)
        
        # Remove scripts, styles, and comments (but keep structure)
        for element in soup(['script', 'style', 'noscript', 'iframe', 'embed', 'object']):
            element.decompose()
        
        # Remove HTML comments
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()
        
        # Find product container FIRST - prioritize large containers that hold all product content
        # We'll remove sidebars AFTER finding the container to avoid removing product content
        product_container = None
        
        # Priority 1: Large product containers (these hold everything)
        # Order matters - check largest containers first
        large_container_selectors = [
            '#content-body',  # OnlyRoses main product container (largest - includes everything)
            '#main-body-copy',  # Main content wrapper
            '#or17prod',  # OnlyRoses product wrapper (smaller - inside content-body)
            '[itemtype*="Product"]',  # Schema.org Product (very reliable)
            '[data-product]',  # Elements with product data attributes
            '[id*="product-detail"]',  # Product detail containers
            '[id*="product"]',  # Any product container
            '[class*="product-detail"]',  # Product detail classes
            '.product-single',  # WooCommerce single product
            '.woocommerce-product',  # WooCommerce product
            '.product-summary',  # WooCommerce product summary
            '[class*="product"]',  # Any product class
            'main.product',  # Semantic HTML main with product class
            'article.product',  # Semantic HTML article with product class
        ]
        
        best_container = None
        best_size = 0
        
        for selector in large_container_selectors:
            try:
                found = soup.select_one(selector)
                if found:
                    # Check if it has substantial content (at least 500 chars of text)
                    text_content = found.get_text(strip=True)
                    if len(text_content) > 500:  # Has substantial content
                        # Keep the LARGEST container (most content)
                        if len(text_content) > best_size:
                            best_container = found
                            best_size = len(text_content)
                            print(f"  ✓ Found product container: {selector} ({len(text_content):,} chars)")
            except Exception:
                continue
        
        if best_container:
            product_container = best_container
        
        # Priority 2: Main content areas
        if not product_container:
            main_content_selectors = [
                'main', '[role="main"]', '#main-content', '.main-content', 
                '#main-body-copy', '.main-body-copy', '.site-main', '#main',
                'article', '[role="article"]', '.content', '#content'
            ]
            for selector in main_content_selectors:
                try:
                    found = soup.select_one(selector)
                    if found:
                        text_content = found.get_text(strip=True)
                        if len(text_content) > 500:  # Has substantial content
                            product_container = found
                            print(f"  ✓ Found main content: {selector} ({len(text_content):,} chars)")
                            break
                except Exception:
                    continue
        
        # Priority 3: Schema.org Product - but find the LARGEST parent container
        if not product_container:
            product_schema = soup.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})
            if product_schema:
                # Walk up the tree to find the largest container
                current = product_schema
                best_container = product_schema
                best_size = len(product_schema.get_text(strip=True))
                
                # Check parents up to body level
                for _ in range(10):  # Max 10 levels up
                    parent = current.find_parent(['div', 'section', 'article', 'main'])
                    if not parent or parent.name == 'body':
                        break
                    parent_size = len(parent.get_text(strip=True))
                    if parent_size > best_size:
                        best_container = parent
                        best_size = parent_size
                    current = parent
                
                if best_size > 500:
                    product_container = best_container
                    print(f"  ✓ Found Schema.org container ({best_size:,} chars)")
        
        # If we found a product container, use it and ALL its children - NO filtering
        if product_container:
            # Keep the ENTIRE container with ALL its content - no filtering at all
            # This preserves descriptions, specs, tabs, reviews, FAQs, everything
            filtered_html = str(product_container)
            found_specific_container = True
            print(f"  ✓ Keeping entire product container ({len(filtered_html):,} chars) - NO filtering")
        else:
            # Fallback: remove sidebars/filters from body but keep everything else
            body = soup.find('body') or soup
            self._remove_sidebar_and_filters(body)
            filtered_html = str(body)
            found_specific_container = False
        
        # Re-parse for minimal cleanup only
        filtered_soup = BeautifulSoup(filtered_html, 'html.parser')
        size_before_related_removal = len(str(filtered_soup))
        
        # CRITICAL: Remove related/alternative products sections to avoid extracting wrong product
        # These sections can confuse the AI into extracting from related products instead of the main product
        # Be VERY specific - only remove sections that are clearly alternative/related product grids
        # Don't remove anything that might be part of the main product (e.g., "related-blogs" is OK)
        related_product_selectors = [
            '#alternative-products',
            '#alternative-products-grid',
            '#alternative-products-title',
            '.alternative-products',
            '.alternative-products-grid',
            '.related-products-grid',
            '.similar-products-grid',
            '[data-alternatives="true"]',  # Only if explicitly marked as alternatives
            '[id="alternative-products"]',
            '[id="alternative-products-grid"]'
        ]
        
        removed_count = 0
        # Get the root element to make sure we don't remove it
        root_elem = filtered_soup.find() if filtered_soup.find() else None
        root_id = id(root_elem) if root_elem else None
        
        for selector in related_product_selectors:
            try:
                for elem in filtered_soup.select(selector):
                    if elem:
                        # NEVER remove the root element (main product container)
                        if id(elem) == root_id:
                            continue
                        
                        # Double-check: only remove if it's clearly a product grid, not main product content
                        elem_text = elem.get_text(strip=True).lower()
                        # If it contains "similar products" or "alternative products", it's safe to remove
                        if 'similar product' in elem_text or 'alternative product' in elem_text or 'related product' in elem_text:
                            removed_count += 1
                            elem.decompose()
            except Exception:
                pass
        
        if removed_count > 0:
            print(f"  ✓ Removed {removed_count} related product section(s)")
        
        # When we found a specific product container, keep EVERYTHING - no filtering
        # The container already has all product content (descriptions, specs, tabs, etc.)
        if found_specific_container:
            # NO filtering at all - just remove related products (already done above)
            # Keep ALL content: descriptions, specs, tabs, reviews, FAQs, images, everything
            filtered_html = str(filtered_soup)
            size_after_related = len(filtered_html)
            
            # Only minimal whitespace cleanup (don't remove content)
            filtered_html = re.sub(r'\s{4,}', ' ', filtered_html)  # Only compress 4+ spaces
            
            # Debug: warn if size dropped dramatically
            if size_before_related_removal > 0:
                reduction_after_related = ((size_before_related_removal - size_after_related) / size_before_related_removal * 100)
                if reduction_after_related > 50:  # If more than 50% was removed
                    print(f"  ⚠ Warning: {reduction_after_related:.1f}% reduction after removing related products - may have removed too much")
        else:
            # More aggressive filtering for fallback (body-level)
            attrs_to_keep = ['class', 'id', 'href', 'src', 'alt', 'title', 'itemprop', 'itemscope', 'itemtype',
                            'width', 'height', 'name', 'value', 'content', 'type', 'role', 'aria-label']
            
            elements_to_remove = []
            for element in filtered_soup.find_all():
                if element is None:
                    continue
                
                has_text = bool(element.get_text(strip=True))
                has_images = bool(element.find('img'))
                has_links = bool(element.find('a'))
                has_children = bool(element.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'span', 'li', 'ul', 'ol', 'img', 'a', 'form', 'input', 'button', 'label', 'section']))
                
                if not has_text and not has_images and not has_links and not has_children:
                    elements_to_remove.append(element)
                    continue
                
                # Clean attributes for fallback case
                if hasattr(element, 'attrs') and element.attrs is not None:
                    try:
                        data_attrs = [attr for attr in element.attrs.keys() if attr.startswith('data-')]
                        attrs_to_keep_full = attrs_to_keep + data_attrs
                        attrs_to_remove = [attr for attr in element.attrs if attr not in attrs_to_keep_full and not attr.startswith('data-')]
                        for attr in attrs_to_remove:
                            try:
                                if any(track in attr.lower() for track in ['analytics', 'gtm', 'ga-', 'fb-', 'tracking']):
                                    del element[attr]
                            except Exception:
                                continue
                    except Exception:
                        continue
            
            for element in elements_to_remove:
                try:
                    element.decompose()
                except Exception:
                    pass
            
            filtered_html = str(filtered_soup)
            filtered_html = re.sub(r'\s{3,}', ' ', filtered_html)
            filtered_html = re.sub(r'>\s{2,}<', '> <', filtered_html)
        
        final_size = len(filtered_html)
        reduction = ((original_size - final_size) / original_size * 100) if original_size > 0 else 0
        print(f"✓ HTML filtered for detail page: {original_size:,} → {final_size:,} chars ({reduction:.1f}% reduction)")
        
        if return_soup:
            return filtered_html, BeautifulSoup(filtered_html, 'html.parser')
        return filtered_html
    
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
        # Keep more attributes if we found a specific container (likely product detail page)
        if found_specific_container:
            attrs_to_keep_base = ['class', 'id', 'href', 'src', 'alt', 'title', 'itemprop', 'itemscope', 'itemtype',
                                 'data-product-id', 'data-sku', 'data-id', 'data-price', 'data-name', 'data-code',
                                 'data-colour', 'data-size', 'data-image', 'data-stock', 'data-product', 'data-category']
        else:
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
        
        # Whitespace cleanup - less aggressive if we found a specific container
        if found_specific_container:
            # Minimal cleanup to preserve structure
            filtered_html = re.sub(r'\s{3,}', ' ', str(filtered_soup))  # Only compress 3+ spaces
            filtered_html = re.sub(r'>\s{2,}<', '> <', filtered_html)  # Preserve single space
        else:
            # More aggressive cleanup for general content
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
    
    def _extract_url_pattern(self, url: str) -> str:
        """
        Extract a URL pattern from a URL for pattern-based filtering.
        Converts specific URLs to patterns (e.g., /info/abc -> /info/*)
        
        Args:
            url: Full URL
            
        Returns:
            URL pattern string (e.g., '/info/*', '/category/roses/*')
        """
        parsed = urlparse(url)
        path_parts = [p for p in parsed.path.strip('/').split('/') if p]  # Remove empty parts
        
        # If path has 2+ parts, create pattern with first part as wildcard
        # e.g., /info/abc -> /info/*, /info/abc/xyz -> /info/*
        if len(path_parts) >= 2:
            pattern = '/' + path_parts[0] + '/*'
        elif len(path_parts) == 1:
            # Single part - check if it looks like a category/listing page
            # If it has hyphens (product-like), don't create pattern (too specific)
            # If it's a single word, use as pattern
            if '-' in path_parts[0]:
                # Looks like a product name, don't create pattern
                pattern = '/' + path_parts[0]
            else:
                # Single word category, create pattern
                pattern = '/' + path_parts[0] + '/*'
        else:
            # Root or empty
            pattern = '/'
        
        return pattern
    
    def _matches_blacklisted_pattern(self, url: str, blacklist: Dict[str, int]) -> bool:
        """
        Check if a URL matches any blacklisted pattern.
        
        Args:
            url: URL to check
            blacklist: Dictionary of patterns and their failure counts
            
        Returns:
            True if URL matches a blacklisted pattern
        """
        pattern = self._extract_url_pattern(url)
        
        # Check if this exact pattern is blacklisted
        if pattern in blacklist and blacklist[pattern] >= 2:
            return True
        
        # Also check if any parent pattern is blacklisted
        # e.g., if /info/* is blacklisted, /info/abc/xyz should also be skipped
        parsed = urlparse(url)
        path_parts = parsed.path.strip('/').split('/')
        
        for i in range(1, len(path_parts) + 1):
            parent_pattern = '/' + '/'.join(path_parts[:i]) + '/*'
            if parent_pattern in blacklist and blacklist[parent_pattern] >= 2:
                return True
        
        return False
    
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
        consecutive_empty_pages = 0  # Track consecutive pages with no products
        max_consecutive_empty = 3  # Stop if 3 consecutive pages have no products
        last_page_soup = None  # Store last page for total count check
        
        # Pattern-based blacklist: track URL patterns that consistently have no products
        # Format: {pattern: failure_count}
        # Example: {'/info/*': 3} means 3 pages from /info/* had no products
        pattern_blacklist: Dict[str, int] = {}
        pattern_failure_threshold = 2  # Blacklist pattern after 2 consecutive failures
        
        # Track how many URLs from each pattern are in the queue
        # Prevents queue from being flooded with URLs from bad patterns
        pattern_queue_counts: Dict[str, int] = {}
        max_urls_per_pattern = 5  # Max URLs from same pattern in queue at once
        
        print(f"\n🔍 Starting crawl from: {start_url}")
        
        # If starting from a product detail page, try to find home/category pages first
        # Check if start_url looks like a product page (has product in path, not a category)
        start_path = urlparse(start_url).path.strip('/')
        if start_path and '-' in start_path and len(start_path.split('/')) == 1:
            # Likely a product page - try to find home/category links
            print("  ℹ️  Starting from product page - will look for category/listing pages...")
        
        while pages_to_visit and page_count < max_pages:
            current_url = pages_to_visit.pop(0)
            
            # Check if URL matches a blacklisted pattern BEFORE processing
            if self._matches_blacklisted_pattern(current_url, pattern_blacklist):
                print(f"  ⊘ Skipping blacklisted URL from queue: {current_url}")
                continue
            
            if current_url in visited_listing_pages:
                continue
                
            visited_listing_pages.add(current_url)
            page_count += 1
            
            # Decrement pattern queue count when we visit a page
            current_pattern = self._extract_url_pattern(current_url)
            if current_pattern in pattern_queue_counts and pattern_queue_counts[current_pattern] > 0:
                pattern_queue_counts[current_pattern] -= 1
            
            print(f"\n📄 Crawling page {page_count}/{max_pages}: {current_url}")
            
            try:
                html = await self.scrape_page(current_url, wait_for_selector)
                soup = BeautifulSoup(html, 'html.parser')
                last_page_soup = soup  # Store for final completeness check
                
                products_found_this_page = 0
                
                # Find all product links using multiple detection methods
                # Method 1: Schema.org Product microdata (most reliable)
                # Look for links with itemprop="url" within Product schema
                for product_container in soup.find_all(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)}):
                    # First priority: links with itemprop="url" (most reliable)
                    product_url_links = product_container.find_all('a', attrs={'itemprop': 'url'}, href=True)
                    for link in product_url_links:
                        href = link.get('href', '')
                        full_url = urljoin(base_domain, href)
                        normalized_url = self.normalize_product_url(full_url)
                        
                        # Validate it's actually a product URL
                        path_parts = urlparse(normalized_url).path.strip('/').split('/')
                        first_part = path_parts[0].lower() if path_parts else ''
                        non_product_indicators = ['', 'my', 'account', 'loyalty', 'wishlist', 'cart', 'checkout',
                                                  'stores', 'store', 'contact', 'help', 'faq', 'about', 'blog',
                                                  'business-roses', 'business', 'service', 'services']
                        
                        if (normalized_url not in product_urls and 
                            base_domain in normalized_url and
                            first_part not in non_product_indicators and
                            len(path_parts) > 0):
                            product_urls.add(normalized_url)
                            products_found_this_page += 1
                            if len(product_urls) % 10 == 0:
                                print(f"  ✓ Found {len(product_urls)} products so far...")
                    
                    # Second priority: any links within product containers (if no itemprop="url" found)
                    if not product_url_links:
                        all_links_in_product = product_container.find_all('a', href=True)
                        for link in all_links_in_product:
                            href = link.get('href', '')
                            # Skip if it's clearly not a product page (filters, categories, etc.)
                            if any(skip in href.lower() for skip in ['/category/', '/filter', '/search', '/cart', '/checkout', '/account', '/login', '/register', '/stores', '/store', '/contact', '/help', '/faq', '/terms', '/privacy', '/cookie']):
                                continue
                            full_url = urljoin(base_domain, href)
                            normalized_url = self.normalize_product_url(full_url)
                            # Skip if already added
                            if normalized_url not in product_urls and base_domain in normalized_url:
                                product_urls.add(normalized_url)
                                products_found_this_page += 1
                                if len(product_urls) % 10 == 0:
                                    print(f"  ✓ Found {len(product_urls)} products so far...")
                
                # Method 2: Pattern-based detection (fallback for sites without Schema.org)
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
                    
                    # Skip if already found via Schema.org method
                    normalized_url = self.normalize_product_url(full_url)
                    if normalized_url in product_urls:
                        continue
                    
                    # Check if it's a product link by pattern
                    if any(pattern in href.lower() for pattern in product_link_patterns):
                        if normalized_url not in product_urls and base_domain in normalized_url:
                            product_urls.add(normalized_url)
                            products_found_this_page += 1
                            if len(product_urls) % 10 == 0:
                                print(f"  ✓ Found {len(product_urls)} products so far...")
                
                # Method 3: Find products in product grid/list containers (even without Schema.org)
                # Look for common product container classes/IDs
                product_containers = soup.find_all(['div', 'article', 'section'], 
                                                  class_=re.compile(r'product|item|card', re.I))
                for container in product_containers:
                    # Skip if it's already a Schema.org product (already processed)
                    if container.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)}):
                        continue
                    
                    # Find links in this container
                    links = container.find_all('a', href=True)
                    for link in links:
                        href = link.get('href', '')
                        # Skip navigation links
                        if any(skip in href.lower() for skip in ['/category/', '/filter', '/search', '/cart', '/checkout', '/account', '/login', '/register', '/blog', '/about', '/stores', '/store', '/contact', '/help', '/faq', '/terms', '/privacy', '/cookie']):
                            continue
                        
                        full_url = urljoin(base_domain, href)
                        normalized_url = self.normalize_product_url(full_url)
                        
                        # STRICT filtering: Only accept URLs that look like product pages
                        path_parts = urlparse(normalized_url).path.strip('/').split('/')
                        
                        # Skip if it's clearly NOT a product page
                        non_product_indicators = [
                            '',  # Home page
                            'my', 'account', 'loyalty', 'wishlist', 'cart', 'checkout',
                            'stores', 'store', 'contact', 'help', 'faq', 'about', 'blog',
                            'terms', 'privacy', 'cookie', 'search', 'login', 'register',
                            'category', 'categories', 'collection', 'collections', 'shop',
                            'business-roses', 'business', 'service', 'services', 'info', 'information'
                        ]
                        
                        # Check if first path part is a non-product indicator
                        first_part = path_parts[0].lower() if path_parts else ''
                        if first_part in non_product_indicators:
                            continue
                        
                        # Products should have descriptive names (usually 2+ words or specific patterns)
                        # Skip very short paths that are likely navigation
                        if len(path_parts) == 0 or (len(path_parts) == 1 and len(first_part) < 5):
                            continue
                        
                        # Must be on the same domain
                        if base_domain not in normalized_url:
                            continue
                        
                        # Must not already be in our lists
                        if normalized_url in product_urls or normalized_url in visited_listing_pages:
                            continue
                        
                        # Additional check: URL should have product-like characteristics
                        # (contains product name patterns, not just single words)
                        is_likely_product = (
                            len(path_parts) >= 1 and
                            '-' in normalized_url or len(path_parts) >= 2  # Products usually have hyphens or multiple path parts
                        )
                        
                        if is_likely_product:
                            product_urls.add(normalized_url)
                            products_found_this_page += 1
                            if len(product_urls) % 10 == 0:
                                print(f"  ✓ Found {len(product_urls)} products so far...")
                
                # Print summary for this page
                print(f"  📦 Found {products_found_this_page} products on this page (total: {len(product_urls)})")
                
                # Track consecutive empty pages and pattern failures
                if products_found_this_page == 0:
                    consecutive_empty_pages += 1
                    
                    # Track pattern failure
                    url_pattern = self._extract_url_pattern(current_url)
                    if url_pattern not in pattern_blacklist:
                        pattern_blacklist[url_pattern] = 0
                    pattern_blacklist[url_pattern] += 1
                    
                    # Blacklist pattern if it fails multiple times
                    if pattern_blacklist[url_pattern] >= pattern_failure_threshold:
                        print(f"  🚫 Blacklisting pattern '{url_pattern}' ({pattern_blacklist[url_pattern]} failures)")
                        # Remove all matching URLs from the queue to save time
                        initial_queue_size = len(pages_to_visit)
                        pages_to_visit = [url for url in pages_to_visit 
                                         if not self._matches_blacklisted_pattern(url, {url_pattern: pattern_blacklist[url_pattern]})]
                        removed_count = initial_queue_size - len(pages_to_visit)
                        if removed_count > 0:
                            print(f"  🗑️  Removed {removed_count} matching URLs from queue")
                    
                    if consecutive_empty_pages >= max_consecutive_empty:
                        print(f"  ⚠️  {consecutive_empty_pages} consecutive pages with no products - may have reached end of catalog")
                        # Don't stop immediately, but warn
                else:
                    consecutive_empty_pages = 0  # Reset counter if we found products
                    # Reset pattern failure count if we found products (pattern is good)
                    url_pattern = self._extract_url_pattern(current_url)
                    if url_pattern in pattern_blacklist:
                        pattern_blacklist[url_pattern] = 0  # Reset failure count
                
                # Check for completeness indicators
                completeness_info = self._check_completeness(soup, current_url)
                if completeness_info:
                    print(f"  ℹ️  Completeness: {completeness_info}")
                
                # Comprehensive pagination and navigation discovery
                pagination_links_found = 0
                # Method 1: Find pagination containers and extract all links
                pagination_selectors = [
                    '.pagination', '.pager', '.page-numbers', '.paging',
                    '[class*="pagination"]', '[class*="pager"]', '[class*="page-numbers"]',
                    '[id*="pagination"]', '[id*="pager"]',
                    'nav[aria-label*="pagination"]', 'nav[aria-label*="Pagination"]'
                ]
                
                for selector in pagination_selectors:
                    try:
                        pagination_container = soup.select_one(selector)
                        if pagination_container:
                            for pagination_link in pagination_container.find_all('a', href=True):
                                href = pagination_link.get('href', '')
                                link_text = pagination_link.get_text(strip=True).lower()
                                
                                # Skip if it's clearly not a pagination link
                                if any(skip in href.lower() for skip in ['/cart', '/checkout', '/account', '/login', '/register', '/contact']):
                                    continue
                                
                                # Accept numbered pages, next, previous, etc.
                                is_pagination = (
                                    link_text.isdigit() or  # Numbered pages (1, 2, 3)
                                    any(word in link_text for word in ['next', 'previous', 'prev', 'more', 'load more', '>', '→', '<', '←', 'first', 'last']) or
                                    'page' in href.lower() or
                                    re.search(r'[?&]page=\d+', href) or  # Query param pagination
                                    re.search(r'/page/\d+', href)  # URL path pagination
                                )
                                
                                if is_pagination:
                                    next_url = urljoin(base_domain, href)
                                    normalized_next = self.normalize_listing_url(next_url)
                                    if (normalized_next not in visited_listing_pages and 
                                        base_domain in normalized_next and
                                        not self._matches_blacklisted_pattern(normalized_next, pattern_blacklist)):
                                        
                                        # Check pattern queue limit
                                        url_pattern = self._extract_url_pattern(normalized_next)
                                        if url_pattern not in pattern_queue_counts:
                                            pattern_queue_counts[url_pattern] = 0
                                        
                                        if pattern_queue_counts[url_pattern] < max_urls_per_pattern:
                                            pages_to_visit.append(normalized_next)
                                            pattern_queue_counts[url_pattern] = pattern_queue_counts.get(url_pattern, 0) + 1
                                            pagination_links_found += 1
                                            if pagination_links_found <= 5:  # Only print first few to avoid spam
                                                print(f"  → Found pagination link: {normalized_next} (text: '{link_text}')")
                    except Exception:
                        continue
                
                # Method 2: Find all links and check for pagination indicators
                for link in soup.find_all('a', href=True):
                    href = link.get('href', '')
                    link_text = link.get_text(strip=True).lower()
                    
                    # Skip if already processed or not relevant
                    if any(skip in href.lower() for skip in ['/cart', '/checkout', '/account', '/login', '/register', '/contact', '/about', '/terms']):
                        continue
                    
                    # Check for pagination indicators
                    is_pagination = (
                        # Text-based indicators
                        (any(word in link_text for word in ['next', 'previous', 'prev', 'more', 'load more', '>', '→', '<', '←', 'first', 'last']) and 
                         ('page' in href.lower() or 'p=' in href.lower() or '/page/' in href.lower())) or
                        # Numbered pagination (standalone numbers that are likely page numbers)
                        (link_text.isdigit() and int(link_text) > 0 and int(link_text) < 1000 and 
                         ('page' in href.lower() or 'p=' in href.lower() or '/page/' in href.lower())) or
                        # Query parameter pagination
                        re.search(r'[?&](page|p)=\d+', href, re.I) or
                        # URL path pagination
                        re.search(r'/page/\d+', href, re.I)
                    )
                    
                    if is_pagination:
                        next_url = urljoin(base_domain, href)
                        normalized_next = self.normalize_listing_url(next_url)
                        if (normalized_next not in visited_listing_pages and 
                            base_domain in normalized_next and
                            not self._matches_blacklisted_pattern(normalized_next, pattern_blacklist)):
                            
                            # Check pattern queue limit
                            url_pattern = self._extract_url_pattern(normalized_next)
                            if url_pattern not in pattern_queue_counts:
                                pattern_queue_counts[url_pattern] = 0
                            
                            if pattern_queue_counts[url_pattern] < max_urls_per_pattern:
                                pages_to_visit.append(normalized_next)
                                pattern_queue_counts[url_pattern] = pattern_queue_counts.get(url_pattern, 0) + 1
                                pagination_links_found += 1
                                if pagination_links_found <= 5:  # Only print first few to avoid spam
                                    print(f"  → Found pagination: {normalized_next}")
                
                # Method 3: Look for category/subcategory links (breadcrumbs, navigation menus)
                # This helps discover different product categories - be VERY aggressive
                category_indicators = ['category', 'collection', 'shop', 'browse', 'catalog', 'products', 'product', 'rose', 'roses']
                skip_pages = ['/stores', '/store', '/contact', '/help', '/faq', '/terms', '/privacy', '/cookie', '/about', '/blog', '/my', '/account', '/loyalty', '/wishlist', '/cart', '/checkout', '/search', '/business-roses', '/business', '/service', '/services']
                
                # Look in navigation menus, main nav, breadcrumbs, headers, footers
                nav_selectors = [
                    'nav', '[role="navigation"]', '.navigation', '.nav', '.main-nav', '.menu', 
                    '.breadcrumb', '.breadcrumbs', 'header nav', 'header', 'footer',
                    '[class*="nav"]', '[class*="menu"]', '[class*="category"]', '[class*="collection"]'
                ]
                nav_containers = []
                for selector in nav_selectors:
                    try:
                        found = soup.select(selector)
                        nav_containers.extend(found)
                    except:
                        continue
                
                # Also check all links on the page (be comprehensive)
                all_links_to_check = []
                for nav in nav_containers:
                    all_links_to_check.extend(nav.find_all('a', href=True))
                
                # If we didn't find many nav links, check ALL links on the page
                if len(all_links_to_check) < 10:
                    all_links_to_check = soup.find_all('a', href=True)
                
                seen_urls = set()  # Track to avoid duplicates
                for link in all_links_to_check:
                    href = link.get('href', '')
                    if not href:
                        continue
                    
                    link_text = link.get_text(strip=True).lower()
                    
                    # Skip if it's a non-product page
                    if any(skip in href.lower() for skip in skip_pages):
                        continue
                    
                    # Skip if it's already a discovered product
                    full_url = urljoin(base_domain, href)
                    normalized_url = self.normalize_listing_url(full_url)
                    
                    # Skip if already seen or in our lists
                    if normalized_url in seen_urls or normalized_url in product_urls or normalized_url in visited_listing_pages:
                        continue
                    seen_urls.add(normalized_url)
                    
                    # Check if it's a category/collection/listing page link
                    path_parts = urlparse(normalized_url).path.strip('/').split('/')
                    first_part = path_parts[0].lower() if path_parts else ''
                    
                    # More permissive: accept if it looks like a listing/category page
                    is_category = (
                        base_domain in normalized_url and
                        normalized_url not in visited_listing_pages and
                        # Has category indicators OR
                        (any(indicator in href.lower() for indicator in category_indicators) or
                         # OR looks like a listing page (1-3 path parts, descriptive name)
                         (1 <= len(path_parts) <= 3 and 
                          first_part not in ['', 'my', 'account', 'loyalty', 'wishlist', 'cart', 'checkout'] and
                          # Not a single word that's too short (likely navigation)
                          not (len(path_parts) == 1 and len(first_part) < 4)))
                    )
                    
                    if is_category:
                        # Check if URL matches a blacklisted pattern
                        if self._matches_blacklisted_pattern(normalized_url, pattern_blacklist):
                            if pagination_links_found <= 15:
                                print(f"  ⊘ Skipped (blacklisted pattern): {normalized_url}")
                            continue
                        
                        # Check pattern queue limit
                        url_pattern = self._extract_url_pattern(normalized_url)
                        if url_pattern not in pattern_queue_counts:
                            pattern_queue_counts[url_pattern] = 0
                        
                        if pattern_queue_counts[url_pattern] >= max_urls_per_pattern:
                            if pagination_links_found <= 15:
                                print(f"  ⊘ Skipped (pattern queue limit): {normalized_url} (pattern: {url_pattern})")
                            continue
                        
                        pages_to_visit.append(normalized_url)
                        pattern_queue_counts[url_pattern] = pattern_queue_counts.get(url_pattern, 0) + 1
                        pagination_links_found += 1
                        if pagination_links_found <= 15:  # Print more to see what's being found
                            print(f"  → Found category/collection: {normalized_url}")
                
                # Method 4: Find home page and main category links (especially important when starting from product page)
                # Look for logo/home links
                home_links = soup.find_all('a', href=True, 
                                         class_=re.compile(r'logo|home|brand', re.I))
                for link in home_links:
                    href = link.get('href', '')
                    if href in ['/', base_domain, base_domain + '/']:
                        home_url = base_domain + '/'
                        normalized_home = self.normalize_listing_url(home_url)
                        if normalized_home not in visited_listing_pages and normalized_home not in pages_to_visit:
                            pages_to_visit.append(normalized_home)
                            pagination_links_found += 1
                            print(f"  → Found home page: {normalized_home}")
                
                # Method 5: Find related products, "shop by", category sections on product pages
                # Look for common product-related sections
                related_sections = soup.find_all(['section', 'div'], 
                                                class_=re.compile(r'related|recommended|similar|category|collection|shop-by|browse', re.I))
                for section in related_sections:
                    links = section.find_all('a', href=True)
                    for link in links:
                        href = link.get('href', '')
                        if not href or any(skip in href.lower() for skip in skip_pages):
                            continue
                        
                        full_url = urljoin(base_domain, href)
                        normalized_url = self.normalize_listing_url(full_url)
                        
                        if (normalized_url not in seen_urls and 
                            normalized_url not in product_urls and 
                            normalized_url not in visited_listing_pages and
                            base_domain in normalized_url):
                            
                            path_parts = urlparse(normalized_url).path.strip('/').split('/')
                            first_part = path_parts[0].lower() if path_parts else ''
                            
                            # Add if it looks like a product or category page
                            if (first_part not in ['', 'my', 'account', 'loyalty'] and
                                len(path_parts) >= 1):
                                # Check if URL matches a blacklisted pattern
                                if self._matches_blacklisted_pattern(normalized_url, pattern_blacklist):
                                    if pagination_links_found <= 20:
                                        print(f"  ⊘ Skipped (blacklisted pattern): {normalized_url}")
                                    continue
                                
                                # Check pattern queue limit
                                url_pattern = self._extract_url_pattern(normalized_url)
                                if url_pattern not in pattern_queue_counts:
                                    pattern_queue_counts[url_pattern] = 0
                                
                                if pattern_queue_counts[url_pattern] >= max_urls_per_pattern:
                                    if pagination_links_found <= 20:
                                        print(f"  ⊘ Skipped (pattern queue limit): {normalized_url}")
                                    continue
                                
                                pages_to_visit.append(normalized_url)
                                pattern_queue_counts[url_pattern] = pattern_queue_counts.get(url_pattern, 0) + 1
                                pagination_links_found += 1
                                seen_urls.add(normalized_url)
                                if pagination_links_found <= 20:
                                    print(f"  → Found related/category link: {normalized_url}")
                
                # Print pagination summary
                if pagination_links_found > 0:
                    print(f"  🔗 Found {pagination_links_found} pagination/navigation links (queue size: {len(pages_to_visit)})")
                else:
                    print(f"  ⚠ No navigation links found - may need to start from a category/listing page")
                
                await asyncio.sleep(1)  # Be respectful
                
            except Exception as e:
                print(f"  ⚠ Error crawling {current_url}: {e}")
                continue
        
        # Final completeness assessment
        print(f"\n{'='*60}")
        print(f"✓ Discovery Complete")
        print(f"{'='*60}")
        print(f"📊 Summary:")
        print(f"  • Pages crawled: {page_count}")
        print(f"  • Products found: {len(product_urls)}")
        print(f"  • Pages remaining in queue: {len(pages_to_visit)}")
        if consecutive_empty_pages > 0:
            print(f"  • Consecutive empty pages at end: {consecutive_empty_pages}")
        
        # Show blacklisted patterns
        blacklisted_patterns = {pattern: count for pattern, count in pattern_blacklist.items() if count >= pattern_failure_threshold}
        if blacklisted_patterns:
            print(f"\n🚫 Blacklisted Patterns (skipped to avoid useless pages):")
            for pattern, failures in sorted(blacklisted_patterns.items(), key=lambda x: x[1], reverse=True):
                print(f"  • {pattern}: {failures} failures")
        
        # Try to get total product count from last page
        total_count = None
        if last_page_soup:
            total_count = self._extract_total_product_count(last_page_soup)
            if total_count:
                print(f"  • Total products on site (from page): {total_count}")
                if len(product_urls) >= total_count:
                    print(f"  ✅ Found {len(product_urls)} products, site shows {total_count} - likely complete!")
                elif len(product_urls) < total_count:
                    missing = total_count - len(product_urls)
                    print(f"  ⚠️  Found {len(product_urls)} products, but site shows {total_count} total - {missing} may be missing")
        
        # Completeness indicators
        completeness_warnings = []
        if len(pages_to_visit) > 0:
            completeness_warnings.append(f"⚠️  {len(pages_to_visit)} pages still in queue (may have more products)")
        if page_count >= max_pages:
            completeness_warnings.append(f"⚠️  Reached max_pages limit ({max_pages}) - may not have found all products")
        if len(product_urls) == 0:
            completeness_warnings.append("❌ No products found - check if product detection is working")
        if consecutive_empty_pages >= max_consecutive_empty:
            completeness_warnings.append(f"⚠️  {consecutive_empty_pages} consecutive empty pages - likely reached end of catalog")
        
        if completeness_warnings:
            print(f"\n⚠️  Completeness Warnings:")
            for warning in completeness_warnings:
                print(f"  {warning}")
        else:
            print(f"\n✅ Completeness Check:")
            print(f"  • All discovered pages have been crawled")
            print(f"  • No pages remaining in queue")
            if page_count < max_pages:
                print(f"  • Did not hit max_pages limit ({page_count} < {max_pages})")
        
        print(f"{'='*60}\n")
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
                    
                    # Images (critical for products) - extract from multiple sources
                    elif elem_name == 'img':
                        # Try multiple sources for image URL (prioritize actual URLs over placeholders)
                        src = (elem.get('data-product-image') or 
                               elem.get('data-image') or 
                               elem.get('data-src') or 
                               elem.get('data-lazy-src') or 
                               elem.get('src') or '')
                        
                        # Skip placeholder/data URIs
                        if src and not src.startswith('data:image'):
                            # Also check srcset for high-res images
                            srcset = elem.get('srcset', '')
                            if srcset:
                                # Extract first URL from srcset (usually highest quality)
                                srcset_urls = re.findall(r'(https?://[^\s,]+)', srcset)
                                if srcset_urls:
                                    src = srcset_urls[0]  # Use highest quality from srcset
                            
                            # Truncate very long URLs (keep domain + path, remove query params if too long)
                            if len(src) > 200:
                                try:
                                    parsed = urlparse(src)
                                    src_short = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                                    if len(src_short) > 200:
                                        src_short = src_short[:197] + "..."
                                    src = src_short
                                except:
                                    src = src[:197] + "..."
                            
                            if src and src not in seen_text:
                                text_parts.append(f"IMG:{src}")  # Compact prefix
                                seen_text.add(src)
                        
                        # Extract alt text
                        alt = elem.get('alt', '')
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
            
            # Get data attributes (critical structured data) - capture ALL product data attributes
            try:
                # Find ALL elements with data-* attributes (not just a few)
                # This captures colors, sizes, images, prices, etc.
                data_elems = soup.find_all(lambda tag: any(attr.startswith('data-') for attr in (tag.attrs or {}).keys()), limit=50)
                
                # Important data attributes to extract
                important_data_attrs = [
                    'data-product-id', 'data-sku', 'data-code', 'data-id',
                    'data-price', 'data-size-price', 'data-name', 'data-product',
                    'data-colour', 'data-color', 'data-size', 'data-image', 
                    'data-product-image', 'data-stock', 'data-category',
                    'data-colours', 'data-sizes', 'data-images', 'data-reviews',
                    'data-set-colour-name', 'data-set-size-name', 'data-set-product-image'
                ]
                
                # Deduplicate by element
                seen_elems = set()
                for elem in data_elems:
                    if not elem or id(elem) in seen_elems:
                        continue
                    seen_elems.add(id(elem))
                    
                    attrs_info = []
                    # Check all data attributes, prioritize important ones
                    for attr in elem.attrs.keys():
                        if attr.startswith('data-'):
                            val = elem.get(attr)
                            if val and str(val).strip():
                                # Use short attribute names for important attrs
                                if attr in important_data_attrs:
                                    short_attr = attr.replace('data-', '').replace('product-', 'p').replace('set-', '').replace('colour', 'col').replace('color', 'col')
                                    # Truncate very long values
                                    val_str = str(val)
                                    if len(val_str) > 100:
                                        val_str = val_str[:97] + "..."
                                    attrs_info.append(f"{short_attr}={val_str}")
                                elif len(attrs_info) < 5:  # Limit to avoid bloat
                                    # Include a few other data attrs
                                    short_attr = attr.replace('data-', '')
                                    val_str = str(val)[:50]  # Truncate
                                    attrs_info.append(f"{short_attr}={val_str}")
                    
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
            
            # Validate that this is actually a product page (not a store/contact/etc page)
            soup_check = BeautifulSoup(html, 'html.parser')
            is_product_page = (
                soup_check.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)}) or
                soup_check.select_one('#or17prod, [id*="product-detail"], [class*="product-detail"], [data-product]') or
                'product' in soup_check.get_text().lower()[:500]  # Quick check in first 500 chars
            )
            
            # Skip if it's clearly not a product page (business/service pages, info pages, etc.)
            skip_indicators = [
                '/stores', '/store', '/contact', '/help', '/faq', '/terms', '/privacy',
                '/business-roses', '/business', '/service', '/services',
                '/info/', '/information', '/about', '/blog'
            ]
            # Check URL path parts too (e.g., /business-roses/hotels should be skipped)
            from urllib.parse import urlparse
            parsed_url = urlparse(product_url)
            path_parts = [p.lower() for p in parsed_url.path.strip('/').split('/') if p]
            
            # Skip if any path part indicates a non-product page
            non_product_paths = ['business-roses', 'business', 'service', 'services', 'stores', 'store', 
                                'contact', 'help', 'faq', 'about', 'blog', 'info', 'information']
            if any(part in non_product_paths for part in path_parts):
                print(f"  ⚠ Skipping non-product page (path indicator): {product_url}")
                return {'url': normalized_url, 'error': 'Not a product page'}
            
            # Also check full URL for skip indicators
            if any(indicator in product_url.lower() for indicator in skip_indicators):
                print(f"  ⚠ Skipping non-product page: {product_url}")
                return {'url': normalized_url, 'error': 'Not a product page'}
            
            # Final validation: require actual product data (price, SKU, product container)
            # Use flexible selectors that work across different site structures
            # Check for price in multiple formats
            has_price = bool(
                soup_check.find(attrs={'data-price'}) or
                soup_check.find(attrs={'itemprop': re.compile(r'price', re.I)}) or
                soup_check.select_one('#or17prod-price, .price, [class*="price"], [id*="price"], [data-price], .product-price, .woocommerce-Price-amount, .amount') or
                re.search(r'[\$£€¥]\s*\d+', soup_check.get_text()[:2000])  # Currency symbol + number
            )
            
            # Check for SKU/product code in multiple formats
            has_sku = bool(
                soup_check.find(attrs={'data-code'}) or
                soup_check.find(attrs={'data-sku'}) or
                soup_check.find(attrs={'itemprop': re.compile(r'sku', re.I)}) or
                soup_check.select_one('[data-sku], [data-code], [class*="sku"], [id*="sku"]')
            )
            
            # Check for product container in multiple formats
            has_product_container = bool(
                soup_check.select_one('#or17prod, [data-product], [class*="product"], [id*="product"], .product-detail, .product-single, .woocommerce-product') or
                soup_check.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})
            )
            
            # Check for common product page indicators
            has_product_indicators = bool(
                soup_check.select_one('form[action*="cart"], form[action*="add-to-cart"], button[class*="cart"], button[class*="buy"], .add-to-cart, .buy-now') or
                soup_check.find('input', {'type': 'submit', 'value': re.compile(r'add.*cart|buy|purchase', re.I)}) or
                'add to cart' in soup_check.get_text().lower()[:1000] or
                'buy now' in soup_check.get_text().lower()[:1000]
            )
            
            # Additional check: Look for business/service indicators in content
            # Only skip if it's clearly a business page AND doesn't have product data
            if not (has_price or has_sku or has_product_container or has_product_indicators):
                page_text_lower = soup_check.get_text().lower()[:1000]  # First 1000 chars
                business_indicators = [
                    'business service', 'corporate service', 'hotels and restaurants',
                    'weekly service', 'consultation', 'bespoke service', 'gifting service'
                ]
                has_business_content = any(indicator in page_text_lower for indicator in business_indicators)
                
                if has_business_content:
                    print(f"  ⚠ Skipping business/service page (no product data): {product_url}")
                    return {'url': normalized_url, 'error': 'Business/service page, not a product'}
                else:
                    # More lenient: if URL looks like a product URL (/product/), allow it even without strict validation
                    if '/product/' in product_url.lower() or '/products/' in product_url.lower() or '/p/' in product_url.lower():
                        print(f"  ⚠ URL looks like product page but no strict validation passed - continuing anyway: {product_url}")
                        # Continue - might be a valid product page with different structure
                    else:
                        print(f"  ⚠ Skipping: No product data (price/SKU/container) found: {product_url}")
                        return {'url': normalized_url, 'error': 'No product data found'}
            
            if not is_product_page:
                print(f"  ⚠ Warning: Page doesn't appear to be a product page, but has product data - continuing: {product_url}")
                # Continue if it has product data even if is_product_page check failed
            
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
                # Filter HTML for product detail page (preserves all product content)
                filtered_html, soup = self.filter_html_for_product_detail(html, return_soup=True)
                
                # Extract structured data (JSON-LD, microdata) - critical for accuracy
                structured_data = self._extract_structured_data(soup)
                
                # For product detail pages, use HTML instead of text to preserve ALL data attributes
                # Text extraction loses critical product data (colors, sizes, images, prices in data-* attributes)
                # Check config for preference (default: use HTML for detail pages)
                try:
                    import config
                    use_html_for_details = getattr(config, 'USE_HTML_FOR_PRODUCT_DETAILS', True)  # Default: True
                except (ImportError, AttributeError):
                    use_html_for_details = os.getenv("USE_HTML_FOR_PRODUCT_DETAILS", "true").lower() == "true"
                
                if use_html_for_details:
                    # Use filtered HTML - preserves all data attributes, structure, colors, sizes, etc.
                    content = filtered_html
                    content_type = "HTML"
                    print("✓ Using HTML for product detail (preserves all data attributes)")
                else:
                    # Fallback to text extraction (less accurate, loses data attributes)
                    content = self.extract_text_content(soup=soup)
                    content_type = "text"
                    print("⚠ Using text extraction (may lose some product data)")
                
                # Store filtered HTML for fallback
                self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                self._filtered_html_cache[cache_key] = filtered_html
                
                # Apply length limits based on content type
                try:
                    import config
                    enable_prioritization = getattr(config, 'ENABLE_SMART_PRIORITIZATION', True)
                    if use_html_for_details:
                        max_length = getattr(config, 'MAX_HTML_LENGTH_FOR_AI', 50000)  # Higher for HTML
                    else:
                        max_length = getattr(config, 'MAX_TEXT_CONTENT_LENGTH', 50000)
                except (ImportError, AttributeError):
                    enable_prioritization = os.getenv("ENABLE_SMART_PRIORITIZATION", "true").lower() == "true"
                    if use_html_for_details:
                        max_length = int(os.getenv("MAX_HTML_LENGTH_FOR_AI", "50000"))
                    else:
                        max_length = int(os.getenv("MAX_TEXT_CONTENT_LENGTH", "50000"))
                
                original_length = len(content)
                
                # For detail pages, only prioritize if content is REALLY long (2x max)
                if len(content) > max_length * 2 and enable_prioritization:
                    if use_html_for_details:
                        # Smart HTML truncation: preserve structure, keep beginning (most important product info)
                        content = self._smart_truncate_html(content, max_length)
                        print(f"✓ HTML smart truncated (very long): {original_length:,} → {len(content):,} chars")
                    else:
                        content = self._prioritize_content(content, max_length, is_listing=False)
                        print(f"✓ Content prioritized (very long): {original_length:,} → {len(content):,} chars")
                elif len(content) > max_length:
                    extended_limit = int(max_length * 1.2)  # Allow 20% more
                    if len(content) <= extended_limit:
                        print(f"✓ Content within extended limit: {original_length:,} chars ({content_type})")
                    elif enable_prioritization:
                        if use_html_for_details:
                            # Smart HTML truncation for moderately long content
                            content = self._smart_truncate_html(content, max_length)
                            print(f"✓ HTML smart truncated: {original_length:,} → {len(content):,} chars")
                        else:
                            content = self._prioritize_content(content, max_length, is_listing=False)
                            print(f"✓ Content prioritized: {original_length:,} → {len(content):,} chars ({content_type})")
                    else:
                        if use_html_for_details:
                            content = self._smart_truncate_html(content, max_length)
                            print(f"⚠ HTML smart truncated: {original_length:,} → {len(content):,} chars")
                        else:
                            content = content[:max_length] + "..."
                            print(f"⚠ Content truncated: {original_length:,} → {max_length:,} chars ({content_type})")
                else:
                    print(f"✓ Content extracted: {original_length:,} chars ({content_type}, within limit: {max_length:,})")
                
                # Cache the result
                self._filtered_content_cache[cache_key] = (content, structured_data)
            
            content, structured_data = self._filtered_content_cache[cache_key]
            
            # If content is empty, fallback to filtered HTML
            if not content or len(content.strip()) == 0:
                print("⚠ Content extraction returned empty, using filtered HTML as fallback")
                # Get filtered HTML from cache if available
                self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                if cache_key in self._filtered_html_cache:
                    content = self._filtered_html_cache[cache_key][:50000]
                elif 'html' in locals():
                    # Re-filter to get HTML as last resort (only if html is available)
                    filtered_html, _ = self.filter_html_for_product_detail(html, return_soup=False)
                    content = filtered_html[:50000]
                else:
                    # No HTML available - this is a problem, but we'll try with empty content
                    print("⚠ Warning: No HTML available for fallback, using empty content")
                    content = "No content available"
            
            # Use compact schema to save tokens
            compact_schema = self._compact_schema(detail_schema)
            
            # Build optimized prompt with structured data - compact format
            structured_data_str = ""
            if structured_data:
                # Use compact JSON (no spaces, minimal formatting)
                structured_data_str = f"\nStructured:{json.dumps(structured_data, separators=(',', ':'), ensure_ascii=False)}\n"
            
            # Store original content and settings for fallback (before prompt generation)
            original_content = content
            original_use_html = use_html_for_details
            
            # Determine content type for prompt
            content_type_hint = "HTML" if len(content) > 1000 and '<' in content[:100] else "text"
            
            # More concise prompt to save tokens - emphasize using structured data
            prompt = f"""Extract product. JSON only.

Fields:{compact_schema}
{structured_data_str}Rules:
- CRITICAL: Extract ONLY the MAIN product, NOT related/similar products
- Use Structured data FIRST if available (most accurate)
- IMPORTANT: Fields with dots (e.g., variants.colors) are NESTED objects. Create nested structure: {{"variants": {{"colors": [...]}}}}, NOT flat "variants.colors"
- Product name: REQUIRED - Use data-name attribute (e.g., data-name="Infinite Rose Silver Palacio"), or h1/h2, or meta name="name"
- SKU: REQUIRED - Use data-code from main container (e.g., data-code="IN-SILVER-PALACIO")
- Product ID: Extract from data-product or data-i attribute
- Price: REQUIRED - Extract from data-price or data-size-price (numeric, e.g., 320), then #or17prod-price, then Structured data
- Currency: REQUIRED - Extract from data-cur (e.g., "GBP"), or price text (£=GBP, $=USD, €=EUR)
- Price display: Formatted price with symbol (e.g., "£320.00") from #or17prod-price
- Tax info: Extract VAT/tax info (e.g., "inc. 20% VAT") from price-tax elements
- Images: REQUIRED - Extract ALL from data-product-image, data-image, srcset, img src. Main image + gallery_images array. Skip data URIs.
- Availability: Extract from stock status, data-stock, or availability text
- Stock count: Extract from data-stock attribute if available
- Product type: Extract from data-category or description (Infinite, Classic, etc)
- Category: Extract from data-category attribute
- Variants: REQUIRED nested object. DO NOT use flat "variants.colors" - use nested structure. Extract from labels with data-colour/data-size attributes. Structure: {{"variants": {{"colors": [{{"name": "color name", "code": "color code", "image_url": "url", "stock": number, "availability": "available/unavailable"}}], "sizes": [{{"name": "size name", "code": "size code", "price": number, "currency": "GBP", "stock": number, "availability": "available/unavailable"}}]}}}}
- Description: REQUIRED - Extract FULL text from:
  * The "ABOUT" tab content (div[data-tab="about"], #or17prod-about, .content-tab[data-tab="about"])
  * Product description paragraphs (p.paragraph, .intro-copy, .product-description)
  * Combine all paragraphs from the ABOUT tab into one full description
  * DO NOT create, generate, or infer descriptions - ONLY extract text that actually exists in the HTML
  * NO DUPLICATES - if same text appears multiple times, use it ONCE only
  * If no description exists on page, use null (do NOT make up descriptions)
  * CRITICAL: If you cannot find description text in the provided HTML, use null - do NOT invent one
- Short description: Extract ONLY from (in this order):
  1. Meta description tag: <meta name="description" content="..."> OR <meta partial-meta="" name="description" value="...">
  2. Meta itemprop="description": <meta itemprop="description" content="...">
  3. If neither meta tag exists, use null (do NOT use first paragraph or create one)
  * DO NOT create, generate, or infer short descriptions - ONLY extract from meta tags
  * If no meta description exists, use null (do NOT make up short descriptions)
  * CRITICAL: If you cannot find a meta description tag in the provided HTML, use null - do NOT invent one
- Specifications: REQUIRED object. Structure: {{"specifications": {{"dimensions": "...", "materials": "...", "rose_count": "...", "vase_info": "..."}}}}
- Features: REQUIRED array - Extract from feature sections (handwritten card, same-day delivery, timed delivery, etc)
- Reviews: REQUIRED nested object. DO NOT use flat "reviews.count" - use nested structure. Structure: {{"reviews": {{"count": number, "average_rating": number or null, "data": array or null}}}}
- FAQs count: Extract from data-faqs attribute
- Delivery locations: Extract from delivery text (e.g., "UK, London, Qatar")
- Delivery options: Extract delivery features (same-day, timed delivery)
- Gallery images: REQUIRED array - All unique image URLs from srcset, data-image, img src
- Remove duplicate sentences/paragraphs from description
- null ONLY if field is truly missing after checking all sources
- CRITICAL: DO NOT generate, create, or infer any content. Only extract what actually exists in the provided HTML/text.
- If a field is not found in the content, use null - never invent or guess values

Content ({content_type_hint}):
{content}

JSON only."""
            
            # Retry with model fallback if quota exceeded
            max_retries = 3
            product_detail = None
            last_error: Optional[Exception] = None
            did_html_timeout_fallback = False
            text_timeout_shrinks = 0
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
                    
                    # Fix flat fields with dots - convert to nested objects
                    # Wrap in try-except to handle any None iteration errors
                    try:
                        product_detail = self._fix_nested_fields(product_detail)
                    except (TypeError, AttributeError) as fix_error:
                        if "'NoneType' object is not iterable" in str(fix_error) or "not iterable" in str(fix_error):
                            print(f"  ⚠ Warning: Error fixing nested fields (None value): {fix_error}")
                            print(f"  ⚠ Attempting to fix by ensuring all variant arrays are lists...")
                            # Ensure variants structure is valid
                            if 'variants' in product_detail:
                                if not isinstance(product_detail['variants'], dict):
                                    product_detail['variants'] = {}
                                if 'colors' in product_detail['variants'] and product_detail['variants']['colors'] is None:
                                    product_detail['variants']['colors'] = []
                                if 'sizes' in product_detail['variants'] and product_detail['variants']['sizes'] is None:
                                    product_detail['variants']['sizes'] = []
                            # Retry fixing
                            try:
                                product_detail = self._fix_nested_fields(product_detail)
                            except Exception as retry_error:
                                print(f"  ⚠ Retry also failed, continuing with unfixed data: {retry_error}")
                        else:
                            raise  # Re-raise if it's a different error
                    
                    product_detail['url'] = normalized_url  # Use normalized URL
                    break  # Success, exit retry loop
                    
                except Exception as e:
                    error_msg = str(e)
                    last_error = e
                    
                    # Check if it's a timeout error and content is very large - try text extraction fallback
                    is_timeout = ("504" in error_msg or "timeout" in error_msg.lower() or 
                                 "timed out" in error_msg.lower() or "DeadlineExceeded" in str(type(e)))
                    
                    # Only do HTML -> text fallback ONCE to avoid looping.
                    if is_timeout and original_use_html and (not did_html_timeout_fallback) and len(original_content) > 35000:
                        # HTML is too large and causing timeouts - fallback to text extraction
                        print(f"⚠ Timeout with large HTML ({len(original_content):,} chars), falling back to text extraction...")
                        try:
                            did_html_timeout_fallback = True
                            # Prevent re-triggering this block when we're already using text prompt
                            original_use_html = False
                            # Get filtered HTML from cache and extract text
                            self._filtered_html_cache = getattr(self, '_filtered_html_cache', {})
                            if cache_key in self._filtered_html_cache:
                                html_for_text = self._filtered_html_cache[cache_key]
                            else:
                                html_for_text = original_content
                            
                            # Re-parse HTML and extract text
                            soup = BeautifulSoup(html_for_text, 'html.parser')
                            content = self.extract_text_content(soup=soup)
                            
                            # Re-apply length limits for text
                            if len(content) > max_length:
                                content = self._prioritize_content(content, max_length, is_listing=False)
                            
                            # Rebuild prompt with text content (use same prompt structure)
                            prompt = f"""Extract product. JSON only.

Fields:{compact_schema}
{structured_data_str}Rules:
- CRITICAL: Extract ONLY the MAIN product, NOT related/similar products
- Use Structured data FIRST if available (most accurate)
- Extract ALL fields from content
- Variants.colors: REQUIRED array - Extract from D: data-colour, data-name, data-code, data-image, data-stock attributes
- Variants.sizes: REQUIRED array - Extract from D: data-size, data-name, data-code, data-price attributes
- Images: REQUIRED - Extract from IMG: prefixes or data-image attributes
- Price: REQUIRED - Extract from P: prefix, data-price, or visible text
- null ONLY if field is truly missing

Content (text):
{content}

JSON only."""
                            
                            # Retry with text extraction (don't count as failed attempt)
                            print(f"Retrying with text extraction ({len(content):,} chars)...")
                            continue
                        except Exception as fallback_error:
                            print(f"⚠ Fallback to text extraction also failed: {fallback_error}")
                            # Continue with normal retry logic

                    # If we're already in text mode and still timing out, shrink text payload and retry.
                    # This is common on long product pages: the model times out even on 15-25k chars of text.
                    if is_timeout and (not original_use_html) and text_timeout_shrinks < 2 and isinstance(content, str) and len(content) > 8000:
                        text_timeout_shrinks += 1
                        new_limit = 10000 if text_timeout_shrinks == 1 else 6000
                        try:
                            if len(content) > new_limit:
                                content = self._prioritize_content(content, new_limit, is_listing=False)
                            prompt = f"""Extract product. JSON only.

Fields:{compact_schema}
{structured_data_str}Rules:
- CRITICAL: Extract ONLY the MAIN product, NOT related/similar products
- Use Structured data FIRST if available (most accurate)
- Extract ALL fields from content
- Variants.colors: REQUIRED array - Extract from D: data-colour, data-name, data-code, data-image, data-stock attributes
- Variants.sizes: REQUIRED array - Extract from D: data-size, data-name, data-code, data-price attributes
- Images: REQUIRED - Extract from IMG: prefixes or data-image attributes
- Price: REQUIRED - Extract from P: prefix, data-price, or visible text
- null ONLY if field is truly missing

Content (text, truncated to {new_limit} chars due to timeouts):
{content}

JSON only."""
                            print(f"⚠ Timeout again in text mode, retrying with shorter text ({len(content):,} chars, limit {new_limit})...")
                            continue
                        except Exception as shrink_error:
                            print(f"⚠ Could not shrink text for retry: {shrink_error}")
                    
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

            # If we exhausted retries without success, fail cleanly (avoid UnboundLocalError later)
            if not isinstance(product_detail, dict):
                raise ValueError(f"Failed to extract product detail after {max_retries} attempts. Last error: {last_error}")
            
            # Cache the result
            self.scraped_products[normalized_url] = product_detail
            
            return product_detail
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            error_traceback = traceback.format_exc()
            
            # Provide clearer error messages for common issues
            if 'TimeoutError' in str(type(e)) or 'timeout' in error_msg.lower():
                if '60000ms' in error_msg or 'PAGE_LOAD_TIMEOUT' in error_msg:
                    print(f"  ⚠ Page load timeout for {product_url} (page took >60s to load)")
                    print(f"    This page may be slow or have network issues. Skipping...")
                else:
                    print(f"  ⚠ Timeout error scraping {product_url}: {error_msg}")
            else:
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
            print("⚠ No product URLs found from initial discovery.")
            print("⚠ This might be a product detail page. Will still crawl navigation links to find all products...")
            # Even if it's a product detail page, we should still discover other products via navigation
            # The discovery function should have found navigation links, but if it didn't, 
            # we'll try to extract products from the page itself as a fallback
            try:
                # Try to extract products from the page (might be a listing page)
                products = await self.scrape_products(start_url, listing_schema, wait_for_selector)
                extracted_urls = [self.normalize_product_url(p.get('url')) for p in products if p.get('url')]
                if extracted_urls:
                    product_urls = list(set(extracted_urls))
                    print(f"✓ Found {len(product_urls)} product URLs from page extraction")
            except Exception as e:
                print(f"⚠ Error extracting products from page: {e}")
                # Continue with empty list - will scrape the start_url as a detail page if needed
        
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