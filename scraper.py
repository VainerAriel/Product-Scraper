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
        self._retry_field_tracker: Dict[str, Set[str]] = {}  # Track failed fields per URL to prevent infinite loops
        self.site_hints: Optional[Dict] = None  # Site structure hints from analysis
    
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
    
    def _validate_against_schema(self, data: dict, schema: dict) -> tuple[bool, list[str]]:
        """
        Validate that extracted data matches the expected schema structure.
        Checks required fields, types, and nested structure correctness.
        
        Args:
            data: Extracted product data dictionary
            schema: Expected schema dictionary
            
        Returns:
            Tuple of (is_valid, list_of_schema_errors)
        """
        errors = []
        
        # Add debug output
        import config as config_module
        if hasattr(config_module, 'DEBUG_VERBOSE_LOGGING') and config_module.DEBUG_VERBOSE_LOGGING:
            print(f"  🔍 Validating schema for data keys: {list(data.keys())[:10]}...")
        
        def validate_field(value, field_schema, field_path: str = "", is_required: bool = False):
            """Recursively validate a field against its schema"""
            if field_path:
                current_path = f"{field_path}."
            else:
                current_path = ""
            
            # Handle nested objects
            if isinstance(field_schema, dict) and not isinstance(value, dict):
                errors.append(f"{current_path}: Expected object but got {type(value).__name__}")
                return
            
            # Handle nested schemas (like variants: {colors: [...]})
            if isinstance(field_schema, dict):
                for key, sub_schema in field_schema.items():
                    nested_path = f"{current_path}{key}"
                    # Check if this nested field is required
                    nested_required = is_required or "required" in str(sub_schema).lower()
                    
                    if isinstance(sub_schema, dict):
                        # Nested object
                        if key in value:
                            validate_field(value[key], sub_schema, nested_path, nested_required)
                        elif nested_required:
                            errors.append(f"{nested_path}: Required nested object missing")
                    elif isinstance(sub_schema, str):
                        # Leaf field - validate type
                        if key in value:
                            field_value = value[key]
                            # Handle "string or array" cases
                            if " or " in sub_schema.lower():
                                type_parts = [p.strip() for p in sub_schema.lower().split(" or ")]
                                type_valid = False
                                for type_part in type_parts:
                                    if "array" in type_part and isinstance(field_value, (list, type(None))):
                                        type_valid = True
                                        break
                                    elif "string" in type_part and isinstance(field_value, (str, type(None))):
                                        type_valid = True
                                        break
                                    elif "object" in type_part and isinstance(field_value, (dict, type(None))):
                                        type_valid = True
                                        break
                                if not type_valid and field_value is not None:
                                    errors.append(f"{nested_path}: Expected {sub_schema} but got {type(field_value).__name__}")
                            elif "array" in sub_schema.lower():
                                if not isinstance(field_value, (list, type(None))):
                                    errors.append(f"{nested_path}: Expected array but got {type(field_value).__name__}")
                                elif field_value and isinstance(field_value, list) and len(field_value) > 0:
                                    # Only validate array items if schema explicitly specifies item type AND field is required
                                    # For optional arrays, be lenient - accept any array structure
                                    if "objects" in sub_schema.lower() and nested_required:
                                        # Validate array items are objects (only for required fields)
                                        for i, item in enumerate(field_value):
                                            if not isinstance(item, dict):
                                                errors.append(f"{nested_path}[{i}]: Expected object but got {type(item).__name__}")
                                    # For optional arrays, don't validate item types - accept any structure
                            elif "string" in sub_schema.lower():
                                if not isinstance(field_value, (str, type(None))):
                                    errors.append(f"{nested_path}: Expected string but got {type(field_value).__name__}")
                            elif "object" in sub_schema.lower():
                                if not isinstance(field_value, (dict, type(None))):
                                    errors.append(f"{nested_path}: Expected object but got {type(field_value).__name__}")
                        elif nested_required:
                            errors.append(f"{nested_path}: Required field missing")
            
            # Check for flat structure when nested is expected
            if isinstance(field_schema, dict):
                for key in field_schema.keys():
                    # Check if flat version exists (e.g., "variants.colors" when schema expects nested)
                    flat_key = f"{current_path}{key}"
                    if flat_key in data:
                        errors.append(f"{flat_key}: Found flat field '{flat_key}' but schema expects nested structure")
        
        # Validate top-level fields
        for field_name, field_schema in schema.items():
            is_required = "required" in str(field_schema).lower() if isinstance(field_schema, str) else False
            
            if isinstance(field_schema, dict):
                # Nested object
                if field_name in data:
                    validate_field(data[field_name], field_schema, field_name, is_required)
                elif is_required:
                    errors.append(f"{field_name}: Required nested object missing")
                # Note: We don't mark nested objects as required here, only leaf fields
            elif isinstance(field_schema, str):
                # Check if it's marked as required in schema description
                if "required" in field_schema.lower() and field_name not in data:
                    errors.append(f"{field_name}: Required field missing")
                elif field_name in data:
                    # Type validation based on schema description
                    value = data[field_name]
                    # Handle "string or array" cases (e.g., specifications.materials)
                    if " or " in field_schema.lower():
                        # Multiple types allowed - check if value matches any
                        type_parts = [p.strip() for p in field_schema.lower().split(" or ")]
                        type_valid = False
                        for type_part in type_parts:
                            if "array" in type_part and isinstance(value, (list, type(None))):
                                type_valid = True
                                break
                            elif "string" in type_part and isinstance(value, (str, type(None))):
                                type_valid = True
                                break
                            elif "object" in type_part and isinstance(value, (dict, type(None))):
                                type_valid = True
                                break
                        if not type_valid and value is not None:
                            errors.append(f"{field_name}: Expected {field_schema} but got {type(value).__name__}")
                    # Single type validation
                    elif "array" in field_schema.lower():
                        if not isinstance(value, (list, type(None))):
                            errors.append(f"{field_name}: Expected array but got {type(value).__name__}")
                    elif "string" in field_schema.lower():
                        if not isinstance(value, (str, type(None), int, float)):  # Allow numbers for prices
                            errors.append(f"{field_name}: Expected string but got {type(value).__name__}")
                    elif "number" in field_schema.lower():
                        if not isinstance(value, (int, float, type(None))):
                            errors.append(f"{field_name}: Expected number but got {type(value).__name__}")
                    elif "object" in field_schema.lower():
                        if not isinstance(value, (dict, type(None))):
                            errors.append(f"{field_name}: Expected object but got {type(value).__name__}")
        
        # Check for flat fields that should be nested
        for key in data.keys():
            if '.' in key and key.split('.')[0] in schema:
                parent = key.split('.')[0]
                if isinstance(schema[parent], dict):
                    errors.append(f"{key}: Found flat field '{key}' but schema expects nested structure under '{parent}'")
        
        # Before returning, log what was checked
        import config as config_module
        if errors and hasattr(config_module, 'DEBUG_VERBOSE_LOGGING') and config_module.DEBUG_VERBOSE_LOGGING:
            print(f"  ⚠️  Schema errors detected: {errors}")
            for error in errors:
                field = error.split(':')[0] if ':' in error else error
                # Try to find the actual value
                if '.' in field:
                    parts = field.split('.')
                    actual_value = data
                    for part in parts:
                        if isinstance(actual_value, dict) and part in actual_value:
                            actual_value = actual_value[part]
                        else:
                            actual_value = None
                            break
                    if actual_value is not None:
                        print(f"    - {field}: actual type = {type(actual_value).__name__}, value preview = {str(actual_value)[:100]}")
                elif field in data:
                    print(f"    - {field}: actual type = {type(data[field]).__name__}, value preview = {str(data[field])[:100]}")
        
        return len(errors) == 0, errors
    
    def _coerce_schema_types(self, data: dict, schema: dict) -> dict:
        """
        Auto-fix common type mismatches (e.g., string to array conversion).
        This helps handle cases where AI returns slightly wrong types that can be easily fixed.
        
        Args:
            data: Extracted product data dictionary (will be modified in-place)
            schema: Expected schema dictionary
            
        Returns:
            Modified data dictionary
        """
        import config as config_module
        debug_mode = hasattr(config_module, 'DEBUG_VERBOSE_LOGGING') and config_module.DEBUG_VERBOSE_LOGGING
        
        def coerce_field(value, field_schema, field_path: str = ""):
            """Recursively coerce field types"""
            if value is None:
                return value
            
            # Handle nested objects
            if isinstance(field_schema, dict):
                if not isinstance(value, dict):
                    # Try to convert to dict if it's a string representation
                    if isinstance(value, str) and value.strip():
                        try:
                            # Try parsing as JSON
                            import json
                            parsed = json.loads(value)
                            if isinstance(parsed, dict):
                                value = parsed
                                if debug_mode:
                                    print(f"  ✓ Auto-fixed: {field_path} converted JSON string to object")
                            else:
                                return value  # Can't coerce
                        except (json.JSONDecodeError, ValueError):
                            return value  # Can't coerce
                    else:
                        return value  # Can't coerce non-dict to dict
                
                # Recursively coerce nested fields
                for key, sub_schema in field_schema.items():
                    nested_path = f"{field_path}.{key}" if field_path else key
                    if key in value:
                        value[key] = coerce_field(value[key], sub_schema, nested_path)
                    elif isinstance(sub_schema, str) and "required" not in sub_schema.lower():
                        # Optional field missing - ensure it's None or appropriate default
                        # Don't add it, just ensure structure is correct
                        pass
                return value
            
            # Handle schema description strings
            if isinstance(field_schema, str):
                schema_lower = field_schema.lower()
                
                # Auto-fix: String to Array (wrap in array)
                if "array" in schema_lower and isinstance(value, str) and value.strip():
                    # Don't wrap empty strings
                    if value.strip():
                        if debug_mode:
                            print(f"  ✓ Auto-fixed: {field_path} converted string '{value[:50]}...' to array")
                        return [value]
                
                # Auto-fix: Single item to Array (for fields expecting arrays)
                if "array" in schema_lower and not isinstance(value, (list, type(None))):
                    # If it's a dict, wrap it in array (e.g., single variant object -> array)
                    if isinstance(value, dict):
                        if debug_mode:
                            print(f"  ✓ Auto-fixed: {field_path} wrapped single object in array")
                        return [value]
                    # If it's a number, wrap it
                    elif isinstance(value, (int, float)):
                        if debug_mode:
                            print(f"  ✓ Auto-fixed: {field_path} wrapped number in array")
                        return [value]
                
                # Auto-fix: String to Number
                if "number" in schema_lower and isinstance(value, str):
                    # Try to parse as number (remove currency symbols, commas)
                    cleaned = value.replace('$', '').replace('£', '').replace('€', '').replace('¥', '').replace(',', '').strip()
                    # Remove common suffixes like "USD", "GBP", etc.
                    cleaned = re.sub(r'\s*(USD|GBP|EUR|EUR|JPY|CAD|AUD)\s*$', '', cleaned, flags=re.IGNORECASE)
                    try:
                        coerced = float(cleaned)
                        if debug_mode:
                            print(f"  ✓ Auto-fixed: {field_path} converted string '{value}' to number {coerced}")
                        return coerced
                    except (ValueError, AttributeError):
                        pass  # Leave as-is if can't parse
                
                # Auto-fix: Number to String (for fields expecting strings but got numbers)
                # Usually we don't want this, but for some fields like "price_display" it might be acceptable
                # Skip for now to avoid false positives
            
            return value
        
        # Coerce top-level fields
        for field_name, field_schema in schema.items():
            if field_name in data:
                data[field_name] = coerce_field(data[field_name], field_schema, field_name)
        
        return data
    
    def _get_nested_field(self, data: dict, field_path: str):
        """
        Get value of nested field like 'variants.colors' from data dict.
        
        Args:
            data: Data dictionary
            field_path: Field path, can be nested (e.g., 'variants.colors')
            
        Returns:
            Field value or None if not found
        """
        if '.' not in field_path:
            return data.get(field_path)
        
        parts = field_path.split('.')
        value = data
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None
            if value is None:
                return None
        return value
    
    def _is_field_populated(self, value) -> bool:
        """
        Check if a field has actual data.
        
        Args:
            value: Field value to check
            
        Returns:
            True if field has data, False otherwise
        """
        if value is None:
            return False
        if isinstance(value, str) and value.strip() == '':
            return False
        # Empty arrays are valid for optional fields (e.g., variants.colors = [] means no variants)
        # Empty dicts are valid (e.g., additional_info = {} is valid)
        if isinstance(value, dict) and len(value) == 0:
            return False  # Empty dict means no data
        return True
    
    def _calculate_completeness_score(self, data: dict, schema: dict) -> tuple[float, list[str], list[str]]:
        """
        Calculate completeness score for extracted product data.
        Recursively analyzes schema to identify required vs optional fields.
        
        Args:
            data: Extracted product data dictionary
            schema: Expected schema dictionary
            
        Returns:
            Tuple of (score 0-1.0, missing_required_fields, missing_optional_fields)
        """
        total_required = 0
        total_optional = 0
        populated_required = 0
        populated_optional = 0
        missing_required = []
        missing_optional = []
        
        def analyze_field(value, field_schema, field_path: str = "", is_required: bool = False):
            """Recursively analyze a field"""
            nonlocal total_required, total_optional, populated_required, populated_optional
            
            if field_path:
                current_path = f"{field_path}."
            else:
                current_path = ""
            
            # Handle nested objects
            if isinstance(field_schema, dict):
                # Check if the parent object exists
                if not isinstance(value, dict):
                    # Parent object missing - count all nested fields as missing
                    for key, sub_schema in field_schema.items():
                        nested_path = f"{current_path}{key}"
                        nested_required = is_required or "required" in str(sub_schema).lower()
                        if nested_required:
                            total_required += 1
                            missing_required.append(nested_path)
                        else:
                            total_optional += 1
                            missing_optional.append(nested_path)
                    return
                
                # Parent object exists - check nested fields
                for key, sub_schema in field_schema.items():
                    nested_path = f"{current_path}{key}"
                    nested_required = is_required or "required" in str(sub_schema).lower()
                    
                    if isinstance(sub_schema, dict):
                        # Nested object
                        if key in value:
                            # Nested object exists - recurse
                            analyze_field(value[key], sub_schema, nested_path, nested_required)
                        else:
                            # Nested object missing
                            if nested_required:
                                total_required += 1
                                missing_required.append(nested_path)
                            else:
                                total_optional += 1
                                missing_optional.append(nested_path)
                    elif isinstance(sub_schema, str):
                        # Leaf field
                        field_value = value.get(key) if isinstance(value, dict) else None
                        
                        if nested_required:
                            total_required += 1
                        else:
                            total_optional += 1
                        
                        # Check if field is populated
                        # For arrays, empty array [] is valid (means no items, not missing)
                        # For optional fields, empty array should count as populated
                        if self._is_field_populated(field_value):
                            if nested_required:
                                populated_required += 1
                            else:
                                populated_optional += 1
                        elif isinstance(field_value, list) and len(field_value) == 0:
                            # Empty array for optional field - count as populated (valid "no items" state)
                            if not nested_required:
                                populated_optional += 1
                            else:
                                # Required field with empty array - count as missing
                                missing_required.append(nested_path)
                        else:
                            # Field is missing or null
                            if nested_required:
                                missing_required.append(nested_path)
                            else:
                                missing_optional.append(nested_path)
            
            # Handle direct schema fields (top-level)
            elif isinstance(field_schema, str):
                is_field_required = is_required or "required" in field_schema.lower()
                
                if is_field_required:
                    total_required += 1
                else:
                    total_optional += 1
                
                if self._is_field_populated(value):
                    if is_field_required:
                        populated_required += 1
                    else:
                        populated_optional += 1
                elif isinstance(value, list) and len(value) == 0:
                    # Empty array for optional field - count as populated
                    if not is_field_required:
                        populated_optional += 1
                    else:
                        missing_required.append(field_path)
                else:
                    if is_field_required:
                        missing_required.append(field_path)
                    else:
                        missing_optional.append(field_path)
        
        # Analyze top-level fields
        for field_name, field_schema in schema.items():
            field_value = data.get(field_name)
            is_required = "required" in str(field_schema).lower() if isinstance(field_schema, str) else False
            
            if isinstance(field_schema, dict):
                # Nested object
                analyze_field(field_value, field_schema, field_name, is_required)
            else:
                # Leaf field
                analyze_field(field_value, field_schema, field_name, is_required)
        
        # Calculate weighted score (required fields weighted more heavily)
        required_fields_score = populated_required / total_required if total_required > 0 else 1.0
        optional_fields_score = populated_optional / total_optional if total_optional > 0 else 1.0
        
        # Weight required fields 70%, optional fields 30%
        completeness_score = (required_fields_score * 0.7) + (optional_fields_score * 0.3)
        
        # Debug logging
        import config as config_module
        if hasattr(config_module, 'DEBUG_VERBOSE_LOGGING') and config_module.DEBUG_VERBOSE_LOGGING:
            print(f"  🔍 Completeness calculation:")
            print(f"    - Total required fields: {total_required}, populated: {populated_required}")
            print(f"    - Total optional fields: {total_optional}, populated: {populated_optional}")
            print(f"    - Required score: {required_fields_score:.1%}, Optional score: {optional_fields_score:.1%}")
            print(f"    - Final weighted score: {completeness_score:.1%}")
            if missing_required:
                print(f"    - Missing required: {missing_required[:5]}")
            if missing_optional:
                print(f"    - Missing optional: {missing_optional[:5]}")
        
        return completeness_score, missing_required, missing_optional
    
    def _get_field_extraction_hints(self, field_name: str, field_schema: dict) -> str:
        """
        Return field-specific extraction hints based on field name patterns.
        
        Args:
            field_name: Name of the field to extract
            field_schema: Schema description for this field
            
        Returns:
            String with extraction hints for this field type
        """
        field_lower = field_name.lower()
        schema_str = str(field_schema).lower() if isinstance(field_schema, str) else ""
        
        hints = []
        
        # Price fields
        if "price" in field_lower:
            hints.append("Check data-price, data-size-price attributes")
            hints.append("Check meta tags: product:price:amount, og:price:amount")
            hints.append("Check <span class='price'>, .product-price, .woocommerce-Price-amount")
            hints.append("Check JavaScript window.product, window.productData variables")
            hints.append("Look for numeric patterns with currency symbols ($, £, €, ¥)")
            hints.append("Check schema.org offers.price, priceSpecification")
        
        # Image fields
        elif "image" in field_lower or "gallery" in field_lower:
            hints.append("Check <img> tags with src, data-src, data-image attributes")
            hints.append("Check srcset attribute for responsive images")
            hints.append("Check og:image, twitter:image meta tags")
            hints.append("Check JSON-LD ImageObject, image array")
            hints.append("Check data-product-image, data-image-url attributes")
            hints.append("Look for image gallery containers with data-gallery or data-images")
        
        # SKU/ID fields
        elif "sku" in field_lower or "id" in field_lower or "code" in field_lower:
            hints.append("Check data-sku, data-code, data-product-id attributes")
            hints.append("Check meta tags: product:retailer_item_id, og:product:retailer_item_id")
            hints.append("Check URL parameters: ?sku=, ?id=, ?productId=")
            hints.append("Check hidden inputs: <input type='hidden' name='sku'>")
            hints.append("Check schema.org sku, productID fields")
            hints.append("Check itemprop='sku' microdata")
        
        # Variant fields
        elif "variant" in field_lower or "color" in field_lower or "size" in field_lower:
            hints.append("Check <select> dropdowns with option values")
            hints.append("Check data-variants JSON attribute")
            hints.append("Check button groups with data-colour, data-size attributes")
            hints.append("Check data-variant-id, data-option attributes")
            hints.append("Look for variant picker UI: .variant-selector, .product-options")
            hints.append("Check JavaScript product.variants, product.options")
        
        # Description fields
        elif "description" in field_lower:
            hints.append("Check meta description tag: <meta name='description'>")
            hints.append("Check itemprop='description' microdata")
            hints.append("Check <div class='description'>, .product-description, .product-details")
            hints.append("Check <p> tags near product title")
            hints.append("Check schema.org description field")
            hints.append("Look for 'ABOUT' tabs or description sections")
        
        # Stock/availability fields
        elif "stock" in field_lower or "availability" in field_lower:
            hints.append("Check data-stock, data-inventory attributes")
            hints.append("Check schema.org availability, availabilityStarts, availabilityEnds")
            hints.append("Look for 'in stock', 'out of stock', 'available', 'unavailable' text patterns")
            hints.append("Check .stock-status, .availability classes")
            hints.append("Check meta availabilityStatus")
        
        # Review fields
        elif "review" in field_lower or "rating" in field_lower:
            hints.append("Check schema.org Review, AggregateRating")
            hints.append("Check .review-count, .rating, .stars classes")
            hints.append("Check data-reviews, data-rating attributes")
            hints.append("Look for star rating UI elements")
            hints.append("Check itemprop='aggregateRating', 'review' microdata")
        
        # Default hints for unknown fields
        if not hints:
            hints.append("Check data-* attributes matching field name")
            hints.append("Check meta tags with property matching field name")
            hints.append("Check schema.org fields matching field name")
            hints.append("Check classes/IDs containing field name")
        
        return " | ".join(hints)
    
    def _generate_enhanced_retry_prompt(self, original_prompt: str, missing_fields: list[str], schema: dict, html_preview: str, schema_errors: list[str] = None) -> str:
        """
        Generate an enhanced retry prompt focusing on missing fields.
        
        Args:
            original_prompt: Original extraction prompt
            missing_fields: List of field names that were missing/null
            schema: Expected schema dictionary
            html_preview: Preview of HTML content (first 2000 chars)
            schema_errors: Optional list of schema validation errors
            
        Returns:
            Enhanced prompt string with field-specific hints
        """
        # Build field-specific hints
        field_hints = []
        for field_name in missing_fields:
            field_schema = schema.get(field_name, {})
            hints = self._get_field_extraction_hints(field_name, field_schema)
            field_hints.append(f"- {field_name}: {hints}")
        
        field_hints_str = "\n".join(field_hints)
        
        # Build schema error messages if any
        schema_errors_str = ""
        if schema_errors:
            schema_errors_str = f"\n\nSCHEMA STRUCTURE ERRORS FOUND:\n" + "\n".join(f"- {err}" for err in schema_errors) + "\n"
            schema_errors_str += "\nCRITICAL: Fix the structure. For example:\n"
            schema_errors_str += "- If schema requires variants.colors, return: {\"variants\": {\"colors\": [...]}}\n"
            schema_errors_str += "- NOT: {\"variants.colors\": [...]} or {\"colors\": [...]}\n"
        
        # Build enhanced prompt
        enhanced_prompt = f"""CRITICAL RETRY: You missed {len(missing_fields)} field(s). Look VERY carefully in the HTML.

MISSING FIELDS THAT MUST BE EXTRACTED:
{field_hints_str}
{schema_errors_str}
EXTRACTION STRATEGY:
1. Search the HTML for each missing field using the hints above
2. Check data-* attributes (data-price, data-sku, data-image, etc.)
3. Check meta tags (<meta name="...", property="...">)
4. Check schema.org microdata (itemtype, itemprop attributes)
5. Check JSON-LD structured data (script type="application/ld+json")
6. Check JavaScript variables (window.product, window.productData)
7. Look for patterns: currency symbols + numbers for prices, <img> tags for images

HTML PREVIEW (first 2000 chars - full HTML follows):
{html_preview[:2000]}...

{original_prompt}

REMEMBER: Return null ONLY if the field is truly not present in the HTML after checking ALL sources above."""
        
        return enhanced_prompt
    
    def _validate_nested_structure(self, data: dict, schema: dict) -> list[str]:
        """
        Validate nested objects/arrays match schema structure.
        
        Args:
            data: Extracted product data dictionary
            schema: Expected schema dictionary
            
        Returns:
            List of structural issues found
        """
        issues = []
        
        # Check for variants structure
        if "variants" in schema:
            if "variants" not in data:
                issues.append("Missing 'variants' object")
            elif not isinstance(data["variants"], dict):
                issues.append("'variants' should be an object, not array or primitive")
            else:
                variants_schema = schema["variants"]
                if isinstance(variants_schema, dict):
                    # Check colors
                    if "colors" in variants_schema:
                        if "colors" not in data["variants"]:
                            issues.append("Missing 'variants.colors' array")
                        elif data["variants"]["colors"] is None:
                            # None is acceptable for optional fields - will be counted in completeness, not structure
                            pass
                        elif not isinstance(data["variants"]["colors"], list):
                            issues.append("'variants.colors' should be an array")
                        elif data["variants"]["colors"] and len(data["variants"]["colors"]) > 0:
                            # Only validate item types if array is not empty
                            # Be lenient - if items are strings (coerced from string), that's acceptable for optional fields
                            first_item = data["variants"]["colors"][0]
                            if not isinstance(first_item, dict):
                                # Check if this is a required field - if optional, be lenient
                                colors_schema = variants_schema.get("colors", "")
                                is_required = "required" in str(colors_schema).lower()
                                # variants.colors is optional (no variants = empty array is fine)
                                # So we accept string arrays - they were coerced from single strings
                                # Only warn if it's explicitly required AND has wrong structure
                                if is_required:
                                    issues.append("'variants.colors' array items should be objects with name/code/image_url")
                                # For optional fields (most common case), accept any array structure
                    
                    # Check sizes
                    if "sizes" in variants_schema:
                        if "sizes" not in data["variants"]:
                            issues.append("Missing 'variants.sizes' array")
                        elif data["variants"]["sizes"] is None:
                            # None is acceptable for optional fields
                            pass
                        elif not isinstance(data["variants"]["sizes"], list):
                            issues.append("'variants.sizes' should be an array")
                        elif data["variants"]["sizes"] and len(data["variants"]["sizes"]) > 0 and not isinstance(data["variants"]["sizes"][0], dict):
                            issues.append("'variants.sizes' array items should be objects with name/code/price")
        
        # Check for specifications structure
        if "specifications" in schema:
            if "specifications" not in data:
                issues.append("Missing 'specifications' object")
            elif not isinstance(data["specifications"], dict):
                issues.append("'specifications' should be an object")
        
        # Check for reviews structure
        if "reviews" in schema:
            if "reviews" not in data:
                issues.append("Missing 'reviews' object")
            elif not isinstance(data["reviews"], dict):
                issues.append("'reviews' should be an object")
        
        # Check for flat fields that should be nested
        for key in data.keys():
            if '.' in key:
                parent = key.split('.')[0]
                if parent in schema:
                    issues.append(f"Found flat field '{key}' but schema expects nested structure under '{parent}'")
        
        return issues
    
    def _build_standardized_prompt(self, schema: dict, content: str, content_type: str, structured_data: dict = None, 
                                   site_hints: str = "", is_listing: bool = False, example_perfect: dict = None, 
                                   example_bad: dict = None, field_hints: str = "") -> str:
        """
        Build a standardized prompt using the prompt engineering template.
        
        Args:
            schema: Extraction schema dictionary
            content: HTML or text content to extract from
            content_type: "HTML" or "text"
            structured_data: Optional structured data (JSON-LD, microdata)
            site_hints: Optional site structure hints string
            is_listing: True if extracting from listing page, False for detail page
            example_perfect: Optional example of perfect output
            example_bad: Optional example of bad output (common mistakes)
            field_hints: Optional field-specific extraction hints
            
        Returns:
            Standardized prompt string
        """
        compact_schema = self._compact_schema(schema)
        
        # Build structured data string
        structured_data_str = ""
        if structured_data:
            structured_data_str = f"\nStructured data (use if available): {json.dumps(structured_data, separators=(',', ':'))}\n"
        
        # Build site hints section
        site_hints_section = ""
        if site_hints:
            site_hints_section = f"\n{site_hints}\n"
        
        # Build example sections
        example_perfect_section = ""
        if example_perfect:
            example_perfect_section = f"""
# PERFECT EXAMPLE OUTPUT
```json
{json.dumps(example_perfect, indent=2)}
```"""
        
        example_bad_section = ""
        if example_bad:
            example_bad_section = f"""
# COMMON MISTAKES TO AVOID (DON'T DO THIS)
```json
{json.dumps(example_bad, indent=2)}
```"""
        else:
            # Default bad example for nested structures
            if not is_listing:
                example_bad_section = """
# COMMON MISTAKES TO AVOID (DON'T DO THIS)
```json
{
  "gallery_images": "https://example.com/image.jpg",  // WRONG: string instead of array
  "variants.colors": ["red", "blue"],  // WRONG: flat structure instead of nested
  "variants": "colors: [...]",  // WRONG: string instead of object
  "variants": {
    "colors": ["red", "blue"]  // WRONG: array of strings instead of array of objects
  },
  "specifications": {
    "materials": ["wood", "metal"]  // OK: array is fine, but string is also OK per schema
  }
}
```
Correct structure:
```json
{
  "gallery_images": ["https://example.com/image1.jpg", "https://example.com/image2.jpg"],  // Array of strings
  "variants": {
    "colors": [
      {"name": "Red", "code": "RED", "image_url": "https://...", "stock": 10, "availability": "available"},
      {"name": "Blue", "code": "BLUE", "image_url": "https://...", "stock": 5, "availability": "available"}
    ],  // Array of objects with name, code, image_url, stock, availability
    "sizes": [
      {"name": "Small", "code": "S", "price": 10, "currency": "USD", "stock": 20, "availability": "available"}
    ]
  },
  "specifications": {
    "materials": "Wood and metal"  // String is OK, or ["Wood", "Metal"] array is also OK
  }
}
```"""
        
        # Build extraction checklist
        extraction_checklist = ""
        if field_hints:
            extraction_checklist = f"""
# EXTRACTION CHECKLIST
{field_hints}"""
        elif is_listing:
            extraction_checklist = """
# EXTRACTION CHECKLIST
- Extract ALL products from the content
- Prices should be numbers (not strings with currency symbols)
- Images should be absolute URLs
- Remove duplicate descriptions (if same text appears multiple times, use it ONCE)
- Return null if field is truly missing"""
        else:
            extraction_checklist = """
# EXTRACTION CHECKLIST
- Extract ONLY the MAIN product, NOT related/similar products
- Use structured data FIRST if available (most accurate)
- gallery_images: MUST be array of strings (URLs), NOT a single string
- variants.colors: MUST be array of objects with {name, code, image_url, stock, availability}, NOT array of strings
- variants.sizes: MUST be array of objects with {name, code, price, currency, stock, availability}
- specifications.materials: Can be string OR array (both are valid per schema)
- Nested fields MUST match structure: {"variants": {"colors": [...]}} NOT flat "variants.colors"
- Don't invent data - if not in HTML, return null
- Check data-* attributes, meta tags, schema.org microdata, JavaScript variables
- If variants don't exist, use: "variants": {"colors": null, "sizes": null} NOT "variants": null"""
        
        # Build task description
        if is_listing:
            task_desc = "Extract products from the content below into EXACTLY this structure. Return a JSON array."
        else:
            task_desc = "Extract product information from the content below into EXACTLY this structure. Return a single JSON object."
        
        # Build the standardized prompt
        prompt = f"""# CONTEXT
You are extracting product data from an e-commerce site.{site_hints_section}{example_perfect_section}

# TASK
{task_desc}

# STRICT RULES
- Return ONLY valid JSON, no preamble or explanation
- Missing data should be null, not empty string or omitted
- Nested fields MUST match structure: {{"variants": {{"colors": [...]}}}} NOT flat array
- Don't invent data - if not in HTML, return null
- Arrays should contain objects with consistent shape
- Prices should be numbers (numeric values)
- Images should be absolute URLs
{example_bad_section}{extraction_checklist}

# HTML CONTENT
{content}

# SCHEMA (REPEAT FOR REINFORCEMENT)
Fields: {compact_schema}
{structured_data_str}

Return ONLY the JSON output:
```json
```"""
        
        return prompt
    
    def _format_site_hints(self, hints: dict) -> str:
        """
        Format site hints dictionary into readable AI instruction string.
        
        Args:
            hints: Dictionary of site structure hints
            
        Returns:
            Formatted string with site hints
        """
        if not hints:
            return ""
        
        formatted = []
        
        if hints.get('has_schema_org'):
            formatted.append("- Site uses schema.org Product markup - prioritize itemtype/itemprop attributes")
        
        if hints.get('price_pattern'):
            patterns = hints['price_pattern']
            if isinstance(patterns, list) and patterns:
                formatted.append(f"- Prices are typically in: {', '.join(patterns[:3])}")
        
        if hints.get('variant_method'):
            formatted.append(f"- Product variants use: {hints['variant_method']}")
        
        if hints.get('image_strategy'):
            strategies = hints['image_strategy']
            if isinstance(strategies, list) and strategies:
                formatted.append(f"- Images found via: {', '.join(strategies[:3])}")
        
        if hints.get('sku_location'):
            locations = hints['sku_location']
            if isinstance(locations, list) and locations:
                formatted.append(f"- SKU/ID found in: {', '.join(locations[:3])}")
        
        if hints.get('stock_indicators'):
            indicators = hints['stock_indicators']
            if isinstance(indicators, list) and indicators:
                formatted.append(f"- Stock status found via: {', '.join(indicators[:2])}")
        
        if hints.get('description_location'):
            locations = hints['description_location']
            if isinstance(locations, list) and locations:
                formatted.append(f"- Descriptions found in: {', '.join(locations[:2])}")
        
        if hints.get('review_patterns'):
            patterns = hints['review_patterns']
            if isinstance(patterns, list) and patterns:
                formatted.append(f"- Reviews found via: {', '.join(patterns[:2])}")
        
        if hints.get('spec_table_format'):
            formatted.append(f"- Specifications use: {hints['spec_table_format']}")
        
        if hints.get('currency'):
            formatted.append(f"- Currency: {hints['currency']}")
        
        confidence = hints.get('confidence', 'unknown')
        if confidence == 'low':
            formatted.append("- ⚠ Note: Site patterns vary - use generic extraction strategies")
        
        if formatted:
            return "SITE STRUCTURE CONTEXT (use this to guide your extraction):\n" + "\n".join(formatted)
        return ""
    
    def _calculate_product_page_confidence(self, soup: BeautifulSoup, url: str) -> tuple[int, str]:
        """
        Calculate confidence score (0-100) that a page is a product detail page.
        
        Args:
            soup: BeautifulSoup object of the page
            url: Page URL
            
        Returns:
            Tuple of (score 0-100, reasoning string)
        """
        score = 0
        reasons = []
        
        # Positive signals (add points)
        if soup.find(attrs={'data-product-id': True}):
            score += 20
            reasons.append("data-product-id found")
        
        if soup.find(attrs={'data-sku': True}) or soup.find(attrs={'data-code': True}):
            score += 20
            reasons.append("data-sku/data-code found")
        
        # Check for "add to cart" text/buttons
        page_text_lower = soup.get_text().lower()[:2000]
        if 'add to cart' in page_text_lower or 'buy now' in page_text_lower:
            score += 15
            reasons.append("add to cart/buy now found")
        
        # Check for variant pickers
        if soup.find('select', attrs={'name': re.compile(r'variant|size|color', re.I)}):
            score += 15
            reasons.append("variant picker found")
        elif soup.find_all(attrs={'data-variant': True}) or soup.find_all(attrs={'data-colour': True}):
            score += 15
            reasons.append("variant attributes found")
        
        # Product URL patterns
        url_lower = url.lower()
        product_paths = ['/p/', '/pd/', '/product/', '/dp/', '/item/', '/products/']
        if any(path in url_lower for path in product_paths):
            score += 10
            reasons.append("product URL pattern")
        
        # Price found
        has_price = bool(
            soup.find(attrs={'data-price'}) or
            soup.find(attrs={'itemprop': re.compile(r'price', re.I)}) or
            soup.select_one('.price, [class*="price"], [id*="price"], [data-price]') or
            re.search(r'[\$£€¥]\s*\d+', page_text_lower)
        )
        if has_price:
            score += 15
            reasons.append("price found")
        
        # SKU found
        has_sku = bool(
            soup.find(attrs={'data-sku'}) or
            soup.find(attrs={'data-code'}) or
            soup.find(attrs={'itemprop': re.compile(r'sku', re.I)})
        )
        if has_sku:
            score += 15
            reasons.append("SKU found")
        
        # Product container found
        has_product_container = bool(
            soup.select_one('[data-product], [class*="product"], [id*="product"], .product-detail') or
            soup.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})
        )
        if has_product_container:
            score += 15
            reasons.append("product container found")
        
        # Negative signals (subtract points)
        # Check URL for non-product paths
        from urllib.parse import urlparse
        parsed_url = urlparse(url)
        path_parts = [p.lower() for p in parsed_url.path.strip('/').split('/') if p]
        
        non_product_paths = ['blog', 'category', 'search', 'stores', 'store', 'contact', 
                            'help', 'faq', 'about', 'info', 'information', 'business', 'service']
        if any(part in non_product_paths for part in path_parts):
            score -= 30
            reasons.append(f"non-product path: {', '.join([p for p in path_parts if p in non_product_paths][:2])}")
        
        # Check for login/register forms - but only penalize if they're the MAIN content AND no product data
        # Login forms in headers/navbars are common and shouldn't disqualify product pages
        # If we have strong product signals (price + container), ignore login forms entirely
        if not (has_price and has_product_container):
            login_forms = soup.find_all('form', attrs={'action': re.compile(r'login|register|sign.*in', re.I)})
            if login_forms:
                # Check if login form is in header/navbar (common, OK) or main content (bad)
                main_content = soup.find('main') or soup.find('article') or soup.find(id=re.compile(r'content|main', re.I))
                forms_in_main_content = False
                
                for form in login_forms:
                    # Check if form is in header/navbar - these are OK
                    form_parent = form.find_parent(['header', 'nav'])
                    if form_parent:
                        # Form is in header/navbar - this is normal, don't penalize
                        continue
                    
                    # Check parent divs/sections for header/navbar indicators
                    form_parent = form.find_parent(['div', 'section'])
                    if form_parent:
                        parent_classes = ' '.join(form_parent.get('class', [])).lower()
                        parent_id = (form_parent.get('id') or '').lower()
                        # If form is in header/navbar, it's OK
                        if 'header' in parent_classes or 'nav' in parent_classes or 'header' in parent_id or 'nav' in parent_id:
                            continue
                    
                    # If form is in main content area, it's suspicious
                    if main_content:
                        # Check if form is descendant of main content
                        if form in main_content.find_all('form'):
                            forms_in_main_content = True
                            break
                    else:
                        # No main content found - check if form takes up significant space (likely main content)
                        form_text = form.get_text(strip=True)
                        if len(form_text) > 100:  # Substantial form content
                            forms_in_main_content = True
                            break
                
                # Only penalize if login form is in main content AND no product data (likely login page)
                if forms_in_main_content and not (has_price or has_sku or has_product_container):
                    score -= 30
                    reasons.append("login form in main content, no product data")
                elif forms_in_main_content:
                    # Has product data but login form in main - slight penalty only
                    score -= 5
                    reasons.append("login form in main content (minor)")
                # If login form is only in header/navbar, don't penalize (this is normal for e-commerce sites)
        
        # Business/service indicators without product data
        if not (has_price or has_sku or has_product_container):
            business_indicators = [
                'business service', 'corporate service', 'hotels and restaurants',
                'weekly service', 'consultation', 'bespoke service'
            ]
            if any(indicator in page_text_lower for indicator in business_indicators):
                score -= 20
                reasons.append("business/service content without product data")
        
        # Ensure score is between 0 and 100
        score = max(0, min(100, score))
        
        reasoning_str = ", ".join(reasons[:5]) if reasons else "no clear indicators"
        
        return score, reasoning_str
    
    def _extract_js_product_data(self, soup: BeautifulSoup) -> Dict:
        """
        Extract product data from JavaScript variables (Phase 6 - Edge Cases).
        Handles platform-specific patterns: Shopify, WooCommerce, Magento, etc.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Dictionary with extracted JS product data
        """
        js_data = {}
        
        try:
            import config
            extract_js = getattr(config, 'EXTRACT_JS_PRODUCT_DATA', True)
        except (ImportError, AttributeError):
            extract_js = os.getenv("EXTRACT_JS_PRODUCT_DATA", "true").lower() == "true"
        
        if not extract_js:
            return js_data
        
        # Platform-specific JS patterns
        js_patterns = [
            (r'window\.productData\s*=\s*({.*?});', 'window.productData'),
            (r'window\.__INITIAL_STATE__\s*=\s*({.*?});', 'window.__INITIAL_STATE__'),
            (r'var\s+product\s*=\s*({.*?});', 'var product'),
            (r'window\.theme\.product\s*=\s*({.*?});', 'window.theme.product (Shopify)'),
            (r'var\s+wc_add_to_cart_params\s*=\s*({.*?});', 'wc_add_to_cart_params (WooCommerce)'),
            (r'window\.productConfig\s*=\s*({.*?});', 'window.productConfig (Magento)'),
            (r'product\s*:\s*({.*?}),', 'product object'),
            (r'"product"\s*:\s*({.*?})', 'product JSON'),
        ]
        
        # Find all script tags
        script_tags = soup.find_all('script')
        for script in script_tags:
            if not script.string:
                continue
            
            script_text = script.string
            
            # Skip JSON-LD scripts (already handled)
            if script.get('type') == 'application/ld+json':
                continue
            
            # Try each pattern
            for pattern, pattern_name in js_patterns:
                matches = re.finditer(pattern, script_text, re.DOTALL)
                for match in matches:
                    try:
                        js_obj_str = match.group(1)
                        
                        # Try parsing strategies in order
                        parsed_data = None
                        
                        # Strategy 1: json.loads()
                        try:
                            parsed_data = json.loads(js_obj_str)
                        except json.JSONDecodeError:
                            pass
                        
                        # Strategy 2: Try json5 (if available) - handles trailing commas, comments
                        if parsed_data is None:
                            try:
                                import json5
                                parsed_data = json5.loads(js_obj_str)
                            except (ImportError, Exception):
                                pass
                        
                        # Strategy 3: ast.literal_eval() - safer than eval()
                        if parsed_data is None:
                            try:
                                import ast
                                parsed_data = ast.literal_eval(js_obj_str)
                            except (ValueError, SyntaxError):
                                pass
                        
                        # Strategy 4: Regex extraction of key-value pairs
                        if parsed_data is None:
                            # Extract simple key-value pairs
                            kv_pattern = r'["\']?(\w+)["\']?\s*:\s*["\']?([^,"\']+)["\']?'
                            kv_matches = re.findall(kv_pattern, js_obj_str[:5000])  # Limit to first 5k chars
                            if kv_matches:
                                parsed_data = dict(kv_matches[:20])  # Limit to 20 pairs
                        
                        if parsed_data and isinstance(parsed_data, dict):
                            # Merge into js_data, prioritizing new data
                            js_data.update(parsed_data)
                            print(f"  ✓ Extracted JS product data from {pattern_name}")
                            break  # Found data, move to next script
                    except Exception as e:
                        continue
        
        return js_data
    
    def _extract_structured_data(self, soup: BeautifulSoup) -> Dict:
        """
        Extract structured data (JSON-LD, microdata, schema.org) from HTML.
        This data is highly accurate and should be preserved.
        Also extracts JavaScript product data (Phase 6).
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Dictionary with structured data
        """
        structured_data = {}
        
        # Extract JS product data (Phase 6)
        js_data = self._extract_js_product_data(soup)
        if js_data:
            structured_data['js_product_data'] = js_data
        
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
    
    def _enforce_token_budget(self, content: str, max_tokens: int = 30000) -> tuple[str, bool]:
        """
        Enforce token budget with smart truncation.
        Returns tuple of (truncated_content, needs_two_pass)
        
        Args:
            content: Content to check/enforce budget on
            max_tokens: Maximum tokens allowed (default 30000)
            
        Returns:
            Tuple of (content, needs_two_pass) where needs_two_pass indicates if two-pass strategy should be used
        """
        # Rough estimate: 1 token ≈ 4 characters
        estimated_tokens = len(content) / 4
        
        if estimated_tokens <= max_tokens:
            return content, False
        
        # If content exceeds token budget significantly (>2x), suggest two-pass
        if estimated_tokens > max_tokens * 2:
            print(f"⚠ Content exceeds token budget ({estimated_tokens:.0f} tokens > {max_tokens}), will use two-pass strategy")
            return content, True
        
        # Otherwise, truncate intelligently
        max_chars = max_tokens * 4
        print(f"⚠ Content exceeds token budget ({estimated_tokens:.0f} tokens > {max_tokens}), truncating to {max_chars:,} chars")
        
        if '<' in content[:100]:  # HTML content
            truncated = self._smart_truncate_html(content, max_chars)
        else:  # Text content
            truncated = self._prioritize_content(content, max_chars, is_listing=False)
        
        return truncated, False
    
    def _extract_priority_content(self, soup: BeautifulSoup) -> tuple[str, str, str]:
        """
        Extract content using 3-tier priority system for product detail pages.
        
        Returns:
            Tuple of (priority_1_content, priority_2_content, priority_3_content)
            - Priority 1: Always keep (schema.org, data-* attributes, main product container, price/title/SKU)
            - Priority 2: Truncate/summarize (reviews text, related products, duplicate content)
            - Priority 3: Remove if space needed (navigation, footer, unrelated sidebars)
        """
        priority_1_elements = []
        priority_2_elements = []
        priority_3_elements = []
        best_container = None
        
        # Priority 1: Critical product data (NEVER truncate)
        # Schema.org Product data
        schema_products = soup.find_all(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})
        for elem in schema_products:
            priority_1_elements.append(elem)
        
        # Elements with ANY data-* attributes (preserve ALL data-*)
        # Use lambda to find all elements with data-* attributes
        data_attr_elements = soup.find_all(lambda tag: tag.attrs and any(attr.startswith('data-') for attr in tag.attrs.keys()))
        for elem in data_attr_elements:
            priority_1_elements.append(elem)
            # Include parent container if it's product-related
            parent = elem.find_parent(['div', 'section', 'article'])
            if parent and ('product' in str(parent.get('class', [])).lower() or 'product' in str(parent.get('id', '')).lower()):
                if parent not in priority_1_elements:
                    priority_1_elements.append(parent)
        
        # Image galleries and carousels (CRITICAL - must preserve)
        # Splide carousels (common image gallery library)
        splide_galleries = soup.select('[id*="splide"], [class*="splide"], [data-splide]')
        priority_1_elements.extend(splide_galleries)
        
        # Generic image galleries
        gallery_selectors = [
            '[id*="gallery"]', '[class*="gallery"]', '[id*="carousel"]', '[class*="carousel"]',
            '[id*="slider"]', '[class*="slider"]', '[id*="images"]', '[class*="images"]',
            '[data-gallery]', '[data-carousel]', '[data-slider]'
        ]
        for selector in gallery_selectors:
            try:
                galleries = soup.select(selector)
                for gallery in galleries:
                    # Only include if it has multiple images (actual gallery, not single image)
                    images = gallery.find_all('img')
                    if len(images) >= 2:
                        priority_1_elements.append(gallery)
                        # Also include parent container if it's a gallery wrapper
                        parent = gallery.find_parent(['div', 'section', 'article'])
                        if parent and ('gallery' in str(parent.get('class', [])).lower() or 'gallery' in str(parent.get('id', '')).lower()):
                            if parent not in priority_1_elements:
                                priority_1_elements.append(parent)
            except Exception:
                continue
        
        # Product images (all images in product context)
        # Find images that are likely product images (not icons, logos, etc.)
        product_images = soup.select('img[src*="product"], img[alt*="product"], img[data-product-image], img[data-image]')
        for img in product_images:
            priority_1_elements.append(img)
            # Include parent container
            parent = img.find_parent(['div', 'section', 'article', 'figure', 'picture'])
            if parent and parent not in priority_1_elements:
                priority_1_elements.append(parent)
        
        # Main product container (find largest one)
        product_container_selectors = [
            '#or17prod', '[data-product]', '[class*="product-detail"]', 
            '[id*="product-detail"]', '.product-single', '.woocommerce-product',
            '[itemtype*="Product"]'
        ]
        best_size = 0
        for selector in product_container_selectors:
            try:
                containers = soup.select(selector)
                for container in containers:
                    size = len(container.get_text(strip=True))
                    if size > best_size:
                        best_container = container
                        best_size = size
            except Exception:
                continue
        
        if best_container and best_container not in priority_1_elements:
            priority_1_elements.append(best_container)
        
        # Price elements
        price_elements = soup.select('.price, [class*="price"], [id*="price"], [data-price]')
        priority_1_elements.extend(price_elements)
        
        # Title/SKU elements
        title_sku = soup.select('h1, h2, [data-name], [data-code], [data-sku]')
        priority_1_elements.extend(title_sku)
        
        # Priority 2: Secondary data (summarize if needed)
        # Review sections (keep count/average, drop review text)
        review_sections = soup.select('[class*="review"], [id*="review"], [class*="rating"]')
        priority_2_elements.extend(review_sections)
        
        # Related products sections
        related_products = soup.select('[class*="related"], [class*="similar"], [id*="related"], [id*="alternative"]')
        priority_2_elements.extend(related_products)
        
        # Priority 3: Remove if space needed
        # Navigation, footer, sidebars
        # IMPORTANT: Don't include galleries here - they're Priority 1!
        nav_footer = soup.select('nav, footer, [class*="nav"], [class*="footer"], [class*="sidebar"], [id*="sidebar"]')
        # Filter out any galleries that might have been incorrectly matched
        nav_footer_filtered = []
        for elem in nav_footer:
            # Skip if it's actually a gallery (has multiple images)
            images = elem.find_all('img')
            if len(images) >= 2:
                # This is a gallery, not navigation - skip it
                continue
            nav_footer_filtered.append(elem)
        priority_3_elements.extend(nav_footer_filtered)
        
        # Build content strings - use the largest container if found
        # Deduplicate elements while preserving order
        seen = set()
        unique_priority_1 = []
        for elem in priority_1_elements:
            elem_id = id(elem)
            if elem_id not in seen:
                seen.add(elem_id)
                unique_priority_1.append(elem)
        
        if best_container:
            # Use the best container and its full content
            # But also ensure galleries are included even if not in best_container
            priority_1_html = str(best_container)
            
            # Check if galleries are already in best_container
            galleries_in_container = best_container.find_all(['div', 'section'], 
                id=re.compile(r'splide|gallery|carousel', re.I), 
                class_=re.compile(r'splide|gallery|carousel', re.I))
            
            # If no galleries found in container, add standalone galleries
            if not galleries_in_container:
                standalone_galleries = []
                for elem in unique_priority_1:
                    # Check if it's a gallery (has multiple images or gallery classes/ids)
                    if elem != best_container:
                        images = elem.find_all('img')
                        elem_id = str(elem.get('id', '')).lower()
                        elem_classes = ' '.join(elem.get('class', [])).lower()
                        if (len(images) >= 2 or 
                            'gallery' in elem_id or 'gallery' in elem_classes or
                            'carousel' in elem_id or 'carousel' in elem_classes or
                            'splide' in elem_id or 'splide' in elem_classes):
                            standalone_galleries.append(elem)
                
                # Prepend galleries to ensure they're included
                if standalone_galleries:
                    gallery_html = '\n'.join(str(g) for g in standalone_galleries if g)
                    priority_1_html = gallery_html + '\n' + priority_1_html
                    print(f"  ✓ Added {len(standalone_galleries)} image galleries to Priority 1 content")
        else:
            # Fallback: combine all priority 1 elements
            priority_1_html = '\n'.join(str(elem) for elem in unique_priority_1 if elem)
        
        priority_2_html = '\n'.join(str(elem) for elem in set(priority_2_elements) if elem)
        priority_3_html = '\n'.join(str(elem) for elem in set(priority_3_elements) if elem)
        
        return priority_1_html, priority_2_html, priority_3_html
    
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
            
            # Give page a moment to fully render (configurable wait for JS-heavy sites)
            try:
                import config
                js_wait = getattr(config, 'WAIT_FOR_JS_RENDER', 2)
            except (ImportError, AttributeError):
                js_wait = int(os.getenv("WAIT_FOR_JS_RENDER", "2"))
            
            await asyncio.sleep(js_wait)
            
            # Edge Case Handling (Phase 6): Detect geo-restrictions
            try:
                import config
                detect_geo = getattr(config, 'DETECT_GEO_RESTRICTIONS', True)
            except (ImportError, AttributeError):
                detect_geo = os.getenv("DETECT_GEO_RESTRICTIONS", "true").lower() == "true"
            
            if detect_geo:
                page_text = await page.inner_text('body')
                geo_restriction_patterns = [
                    'not available in your region',
                    'not available in your country',
                    'geographic restrictions',
                    'region not supported'
                ]
                if any(pattern in page_text.lower() for pattern in geo_restriction_patterns):
                    print(f"  ⚠ Warning: Page may have geo-restrictions - product data may be incomplete")
            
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
        # BUT: Also check for sibling containers with image galleries
        if product_container:
            # Try to find parent container that holds both gallery and details
            # Look for parent with grid/flex/container classes (common layout patterns)
            parent_container = None
            parent = product_container.find_parent(['div', 'section', 'article', 'main'], 
                class_=re.compile(r'grid|flex|container|row|columns|product.*container|product.*wrapper', re.I))
            
            if parent:
                # Check if parent has multiple children (gallery + details)
                children = [c for c in parent.children if hasattr(c, 'name') and c.name and c.name not in ['script', 'style']]
                if len(children) > 1:
                    # Check if any sibling has images (likely a gallery)
                    has_gallery_sibling = False
                    for child in children:
                        if child != product_container and hasattr(child, 'find_all'):
                            images = child.find_all('img', limit=2)
                            if len(images) >= 2:
                                has_gallery_sibling = True
                                break
                    
                    if has_gallery_sibling:
                        parent_container = parent
                        print(f"  ✓ Found parent container with {len(children)} children (includes gallery + details)")
            
            if parent_container:
                # Keep the entire parent (includes gallery + details)
                filtered_html = str(parent_container)
                found_specific_container = True
                print(f"  ✓ Keeping parent container with gallery + details ({len(filtered_html):,} chars)")
            else:
                # Keep the product container, but also look for sibling image galleries
                filtered_html = str(product_container)
                found_specific_container = True
                
                # Look for sibling containers with image galleries
                gallery_siblings = []
                
                # Check previous siblings (gallery often comes before details)
                for sibling in product_container.find_previous_siblings():
                    if hasattr(sibling, 'find_all') and hasattr(sibling, 'name') and sibling.name:
                        images = sibling.find_all('img', limit=3)
                        if len(images) >= 2:  # Has at least 2 images
                            gallery_siblings.append(sibling)
                            print(f"  ✓ Found sibling image gallery (previous) with {len(images)} images")
                            break  # Only take first gallery found
                
                # Also check next siblings (some sites put gallery after)
                if not gallery_siblings:
                    for sibling in product_container.find_next_siblings():
                        if hasattr(sibling, 'find_all') and hasattr(sibling, 'name') and sibling.name:
                            images = sibling.find_all('img', limit=3)
                            if len(images) >= 2:  # Has at least 2 images
                                gallery_siblings.append(sibling)
                                print(f"  ✓ Found sibling image gallery (next) with {len(images)} images")
                                break  # Only take first gallery found
                
                # Prepend gallery siblings to filtered content
                if gallery_siblings:
                    gallery_html = ''.join(str(g) for g in gallery_siblings)
                    filtered_html = gallery_html + filtered_html
                    print(f"  ✓ Prepended sibling gallery ({len(gallery_html):,} chars) to product container")
                else:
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
        
        # Apply 3-tier priority system and token budget enforcement
        try:
            import config
            use_priority_system = getattr(config, 'USE_TWO_PASS_FOR_LARGE_PAGES', True)
            max_tokens = getattr(config, 'MAX_TOKENS_PER_REQUEST', 30000)
            detail_max_length = getattr(config, 'DETAIL_HTML_MAX_LENGTH', 50000)
        except (ImportError, AttributeError):
            use_priority_system = os.getenv("USE_TWO_PASS_FOR_LARGE_PAGES", "true").lower() == "true"
            max_tokens = int(os.getenv("MAX_TOKENS_PER_REQUEST", "30000"))
            detail_max_length = int(os.getenv("DETAIL_HTML_MAX_LENGTH", "50000"))
        
        # Extract priority content
        priority_1, priority_2, priority_3 = self._extract_priority_content(filtered_soup)
        
        # Estimate tokens
        estimated_tokens = len(filtered_html) / 4
        
        # If content is within limits, return as-is
        if estimated_tokens <= max_tokens and len(filtered_html) <= detail_max_length:
            final_size = len(filtered_html)
            reduction = ((original_size - final_size) / original_size * 100) if original_size > 0 else 0
            print(f"✓ HTML filtered for detail page: {original_size:,} → {final_size:,} chars ({reduction:.1f}% reduction)")
            
            if return_soup:
                return filtered_html, BeautifulSoup(filtered_html, 'html.parser')
            return filtered_html
        
        # Content exceeds limits - use priority system
        print(f"⚠ Content exceeds limits ({estimated_tokens:.0f} tokens, {len(filtered_html):,} chars), applying 3-tier priority system...")
        
        # Assemble: Always include Priority 1, add Priority 2 if space allows, skip Priority 3
        assembled_html = priority_1
        
        # Add Priority 2 if we have space
        priority_2_tokens = len(priority_2) / 4
        remaining_tokens = max_tokens - (len(priority_1) / 4)
        
        if remaining_tokens > priority_2_tokens * 0.5:  # Add if we have at least 50% space for it
            assembled_html += "\n" + priority_2
            print(f"  ✓ Included Priority 2 content ({len(priority_2):,} chars)")
        else:
            # Summarize Priority 2 instead
            if priority_2:
                assembled_html += "\n<!-- Related products and reviews sections summarized -->"
                print(f"  ⚠ Summarized Priority 2 content ({len(priority_2):,} chars → summary)")
        
        # Priority 3 is excluded (navigation, footer, etc.)
        if priority_3:
            print(f"  ⊘ Excluded Priority 3 content ({len(priority_3):,} chars - navigation/footer)")
        
        # Apply token budget enforcement
        final_html, needs_two_pass = self._enforce_token_budget(assembled_html, max_tokens)
        
        final_size = len(final_html)
        reduction = ((original_size - final_size) / original_size * 100) if original_size > 0 else 0
        print(f"✓ HTML filtered with priority system: {original_size:,} → {final_size:,} chars ({reduction:.1f}% reduction)")
        
        if needs_two_pass:
            print(f"  ℹ️  Content still large, two-pass strategy will be used if extraction fails")
        
        if return_soup:
            return final_html, BeautifulSoup(final_html, 'html.parser')
        return final_html
    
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
        
        # Debug: Save filtered content for inspection (legacy)
        try:
            import config
            debug_html = getattr(config, 'DEBUG_HTML', False)
        except (ImportError, AttributeError):
            debug_html = os.getenv("DEBUG_HTML", "false").lower() == "true"
        
        if debug_html:
            with open("filtered_html_debug.html", "w", encoding="utf-8") as f:
                f.write(content)
            print("  💡 Debug: Saved filtered content to filtered_html_debug.html")
        
        # Build standardized prompt using prompt engineering template
        site_hints_str = ""
        if hasattr(self, 'site_hints') and self.site_hints:
            site_hints_str = self._format_site_hints(self.site_hints) if hasattr(self, '_format_site_hints') else ""
        
        prompt = self._build_standardized_prompt(
            schema=extraction_schema,
            content=content,
            content_type=content_type,
            structured_data=structured_data,
            site_hints=site_hints_str,
            is_listing=True
        )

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
                
                # VALIDATION & RETRY LOGIC (Phase 1)
                try:
                    import config
                    enable_validation = getattr(config, 'ENABLE_VALIDATION', True)
                    min_completeness = getattr(config, 'MIN_COMPLETENESS_SCORE', 0.5)
                    max_extraction_retries = getattr(config, 'MAX_EXTRACTION_RETRIES', 2)
                    retry_backoff = getattr(config, 'RETRY_BACKOFF_SECONDS', [2, 5])
                except (ImportError, AttributeError):
                    enable_validation = os.getenv("ENABLE_VALIDATION", "true").lower() == "true"
                    min_completeness = float(os.getenv("MIN_COMPLETENESS_SCORE", "0.5"))
                    max_extraction_retries = int(os.getenv("MAX_EXTRACTION_RETRIES", "2"))
                    retry_backoff = [2, 5]
                
                if enable_validation and len(products) > 0:
                    # Validate each product and retry if needed
                    validated_products = []
                    url_hash = str(hash(html))[:16]  # Use hash of HTML as identifier
                    batch_needs_retry = False
                    retry_reason = ""
                    
                    for product_idx, product in enumerate(products):
                        # Auto-fix type mismatches before validation
                        product = self._coerce_schema_types(product, extraction_schema)
                        products[product_idx] = product  # Update in-place
                        
                        # Schema validation first
                        schema_valid, schema_errors = self._validate_against_schema(product, extraction_schema)
                        nested_issues = self._validate_nested_structure(product, extraction_schema)
                        all_schema_errors = schema_errors + nested_issues
                        
                        # Calculate completeness
                        completeness_score, missing_required, missing_optional = self._calculate_completeness_score(product, extraction_schema)
                        
                        # Track failed fields for this URL
                        if url_hash not in self._retry_field_tracker:
                            self._retry_field_tracker[url_hash] = set()
                        
                        # Filter out fields that failed 2x already (persistent failures)
                        # Filter persistent failures by what's actually STILL missing in final response
                        tracked_failures = self._retry_field_tracker.get(url_hash, set())
                        persistent_failures = []
                        for field in tracked_failures:
                            # Check if field is STILL null/empty in final response
                            value = self._get_nested_field(product, field)
                            # Only mark as persistent if truly missing (not empty dict/array for optional fields)
                            is_missing = (
                                value is None or
                                (isinstance(value, str) and value.strip() == '') or
                                (isinstance(value, dict) and len(value) == 0 and field not in ['additional_info']) or  # Empty dict for additional_info is valid
                                (isinstance(value, list) and len(value) == 0 and 'colors' not in field and 'sizes' not in field)  # Empty arrays for variants are valid
                            )
                            if is_missing:
                                persistent_failures.append(field)
                        
                        missing_required_filtered = [f for f in missing_required if f not in persistent_failures]
                        missing_optional_filtered = [f for f in missing_optional if f not in persistent_failures]
                        
                        # Don't adjust completeness score - use the one from _calculate_completeness_score()
                        # The score already accounts for what's populated vs missing
                        # Persistent failures filtering only affects which fields we retry for
                        
                        # Determine if retry is needed
                        needs_retry = False
                        
                        # Debug logging before comparison
                        import config as config_module
                        if hasattr(config_module, 'DEBUG_VERBOSE_LOGGING') and config_module.DEBUG_VERBOSE_LOGGING:
                            print(f"  🐛 DEBUG: completeness_score = {completeness_score}, type = {type(completeness_score)}")
                            print(f"  🐛 DEBUG: min_completeness = {min_completeness}")
                            print(f"  🐛 DEBUG: Comparison result = {completeness_score < min_completeness}")
                        
                        if all_schema_errors:
                            needs_retry = True
                            retry_reason = f"Schema structure errors: {', '.join(all_schema_errors[:3])}"
                        elif completeness_score < min_completeness:
                            needs_retry = True
                            retry_reason = f"Low completeness ({completeness_score:.1%} < {min_completeness:.1%})"
                        
                        # Retry logic
                        if needs_retry and attempt < max_retries - 1:
                            # Check if we've already retried this page enough times
                            validation_retry_count = getattr(self, '_validation_retry_count', {}).get(url_hash, 0)
                            if validation_retry_count >= max_extraction_retries:
                                # Max validation retries reached, accept what we have
                                print(f"  ⚠ Product {product_idx + 1}: Max validation retries reached, accepting current result")
                            else:
                                # Generate enhanced retry prompt for this product
                                html_preview = content[:2000] if len(content) > 2000 else content
                                enhanced_prompt = self._generate_enhanced_retry_prompt(
                                    prompt, 
                                    missing_required_filtered + missing_optional_filtered,
                                    extraction_schema,
                                    html_preview,
                                    all_schema_errors
                                )
                                
                                # Update prompt for retry
                                prompt = enhanced_prompt
                                
                                # Mark failed fields for tracking
                                for field in missing_required_filtered + missing_optional_filtered:
                                    if field in persistent_failures:
                                        # Already failed once, mark as persistent
                                        print(f"  ⚠ Field '{field}' failed 2x, assuming not on page")
                                    else:
                                        self._retry_field_tracker[url_hash].add(field)
                                
                                # Mark batch for retry
                                batch_needs_retry = True
                                if not hasattr(self, '_validation_retry_count'):
                                    self._validation_retry_count = {}
                                self._validation_retry_count[url_hash] = validation_retry_count + 1
                                
                                print(f"  ⚠ Product {product_idx + 1}: {retry_reason}. Will retry extraction...")
                                # Don't break - continue validating other products, but mark for retry
                        
                        # Add metadata to product
                        product['_metadata'] = {
                            'extraction_quality': 'high' if completeness_score > 0.7 else 'medium' if completeness_score > 0.5 else 'low',
                            'completeness_score': round(completeness_score, 3),
                            'missing_fields': {
                                'required': missing_required_filtered,
                                'optional': missing_optional_filtered,
                                'persistent': list(persistent_failures)
                            },
                            'retry_count': attempt + 1,
                            'validation_retry_count': getattr(self, '_validation_retry_count', {}).get(url_hash, 0),
                            'model_used': self.model_name,
                            'schema_valid': schema_valid,
                            'schema_errors': all_schema_errors
                        }
                        
                        validated_products.append(product)
                    
                    # If batch needs retry, continue to next attempt
                    if batch_needs_retry and attempt < max_retries - 1:
                        validation_retry_count = getattr(self, '_validation_retry_count', {}).get(url_hash, 0)
                        if validation_retry_count < max_extraction_retries:
                            # Use backoff from config
                            backoff_time = retry_backoff[min(validation_retry_count, len(retry_backoff) - 1)]
                            print(f"  ⏳ Waiting {backoff_time}s before validation retry...")
                            await asyncio.sleep(backoff_time)
                            continue
                    
                    # All products validated, return them
                    # Log persistent failures if any
                    if url_hash in self._retry_field_tracker and self._retry_field_tracker[url_hash]:
                        persistent_fields = list(self._retry_field_tracker[url_hash])
                        print(f"  ℹ️  Fields not found after 2 attempts: {persistent_fields}")
                        # Provide actionable error message
                        if len(persistent_fields) > 3:
                            print(f"  💡 Suggestion: {len(persistent_fields)} fields persistently missing. Possible causes:")
                            print(f"     (1) Data in JavaScript not HTML - enable EXTRACT_JS_PRODUCT_DATA")
                            print(f"     (2) Site uses non-standard structure - check debug output")
                            print(f"     (3) Page is actually category/listing page - check URL patterns")
                            print(f"     Enable DEBUG_MODE for detailed analysis")
                    
                    # DEBUG MODE OUTPUT (Phase 4)
                    try:
                        import config
                        debug_mode = getattr(config, 'DEBUG_MODE', False)
                        debug_output_dir = getattr(config, 'DEBUG_OUTPUT_DIR', 'debug_output/')
                    except (ImportError, AttributeError):
                        debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
                        debug_output_dir = os.getenv("DEBUG_OUTPUT_DIR", "debug_output/")
                    
                    if debug_mode:
                        import hashlib
                        os.makedirs(debug_output_dir, exist_ok=True)
                        page_id = hashlib.md5(str(hash(html)).encode()).hexdigest()[:8]
                        
                        try:
                            import config
                            save_html = getattr(config, 'DEBUG_SAVE_HTML', True)
                            save_prompts = getattr(config, 'DEBUG_SAVE_PROMPTS', True)
                            save_responses = getattr(config, 'DEBUG_SAVE_RESPONSES', True)
                            save_filtered = getattr(config, 'DEBUG_SAVE_FILTERED_HTML', True)
                            save_structured = getattr(config, 'DEBUG_SAVE_STRUCTURED_DATA', True)
                            verbose_logging = getattr(config, 'DEBUG_VERBOSE_LOGGING', True)
                        except (ImportError, AttributeError):
                            save_html = True
                            save_prompts = True
                            save_responses = True
                            save_filtered = True
                            save_structured = True
                            verbose_logging = True
                        
                        if save_html:
                            with open(f"{debug_output_dir}/{page_id}_original.html", "w", encoding="utf-8") as f:
                                f.write(html)
                        
                        if save_filtered:
                            with open(f"{debug_output_dir}/{page_id}_filtered.html", "w", encoding="utf-8") as f:
                                f.write(content)
                        
                        if save_prompts:
                            with open(f"{debug_output_dir}/{page_id}_prompt.txt", "w", encoding="utf-8") as f:
                                f.write(f"URL: (listing page)\n\n{prompt}")
                        
                        if save_responses:
                            with open(f"{debug_output_dir}/{page_id}_response.json", "w", encoding="utf-8") as f:
                                json.dump(validated_products, f, indent=2, ensure_ascii=False)
                        
                        if save_structured:
                            with open(f"{debug_output_dir}/{page_id}_structured.json", "w", encoding="utf-8") as f:
                                json.dump(structured_data, f, indent=2, ensure_ascii=False)
                        
                        if verbose_logging:
                            print(f"\n{'='*80}")
                            print(f"DEBUG: Processing listing page")
                            print(f"Page ID: {page_id}")
                            print(f"Original HTML length: {len(html):,}")
                            print(f"Filtered content length: {len(content):,}")
                            print(f"Structured data found: {len(structured_data)} items")
                            print(f"Products extracted: {len(validated_products)}")
                            if validated_products:
                                avg_score = sum(p.get('_metadata', {}).get('completeness_score', 0) for p in validated_products) / len(validated_products)
                                print(f"Average completeness score: {avg_score:.1%}")
                            print(f"Debug files saved to: {debug_output_dir}/{page_id}_*")
                            print(f"{'='*80}\n")
                    
                    return validated_products
                
                # Validation disabled or no products, return as-is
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
                    # Provide actionable error message
                    error_msg = str(e)
                    print(f"Error during AI extraction: {error_msg}")
                    
                    # Add actionable suggestions based on error type
                    if 'timeout' in error_msg.lower():
                        print(f"  💡 Suggestion: Content may be too large. Try reducing MAX_HTML_LENGTH_FOR_AI or enable two-pass strategy")
                    elif 'quota' in error_msg.lower() or '429' in error_msg:
                        print(f"  💡 Suggestion: API quota/rate limit. Reduce MAX_CONCURRENT_PRODUCTS or check API key usage")
                    else:
                        print(f"  💡 Suggestion: Enable DEBUG_MODE to diagnose. Check if site structure differs from expected patterns")
                    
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
            
            # Validate that this is actually a product page using confidence scoring (Phase 5)
            soup_check = BeautifulSoup(html, 'html.parser')
            confidence_score, confidence_reasoning = self._calculate_product_page_confidence(soup_check, product_url)
            
            # Only scrape if confidence > 60, skip if < 30
            if confidence_score < 30:
                print(f"  ⊘ Skipping: Low confidence ({confidence_score}/100) - {confidence_reasoning}")
                return {'url': normalized_url, 'error': f'Not a product page (confidence: {confidence_score}/100)'}
            elif confidence_score < 60:
                print(f"  ⚠ Low confidence ({confidence_score}/100) - {confidence_reasoning}, but continuing...")
            
            # Confidence scoring handles all validation - old code removed for clarity
            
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
                
                # Edge Case Handling (Phase 6): Expand image galleries if enabled
                try:
                    import config
                    expand_galleries = getattr(config, 'EXPAND_IMAGE_GALLERIES', False)
                except (ImportError, AttributeError):
                    expand_galleries = os.getenv("EXPAND_IMAGE_GALLERIES", "false").lower() == "true"
                
                if expand_galleries:
                    # Look for image gallery containers and try to expand them
                    gallery_containers = soup.select('[class*="gallery"], [id*="gallery"], [class*="carousel"], [data-gallery]')
                    if gallery_containers:
                        print(f"  ℹ️  Found {len(gallery_containers)} image gallery container(s) - consider enabling EXPAND_IMAGE_GALLERIES for better image extraction")
                        # Note: Actual expansion would require browser interaction, which is complex
                        # For now, we just detect and log
                
                # Extract structured data (JSON-LD, microdata, JS data) - critical for accuracy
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
            
            # Store original content and settings for fallback (before prompt generation)
            original_content = content
            original_use_html = use_html_for_details
            
            # Determine content type for prompt
            content_type_hint = "HTML" if len(content) > 1000 and '<' in content[:100] else "text"
            
            # Build standardized prompt using prompt engineering template
            site_hints_str = ""
            if hasattr(self, 'site_hints') and self.site_hints:
                site_hints_str = self._format_site_hints(self.site_hints)
            
            # Build field-specific hints for detail pages
            field_hints_detail = """- Product name: Check data-name attribute, h1/h2 tags, meta name="name"
- SKU: Check data-code, data-sku attributes, meta tags, URL parameters
- Price: Check data-price, data-size-price, .price classes, schema.org offers.price
- Currency: Check data-cur attribute, currency symbols in price text
- Images: Check data-product-image, data-image, srcset, img src attributes, og:image meta
- Variants: Check data-colour, data-size attributes, <select> dropdowns, button groups
- Description: Check meta description, itemprop='description', .description classes, ABOUT tabs
- Stock: Check data-stock attribute, availability schema.org, "in stock" text patterns
- Reviews: Check schema.org AggregateRating, .review-count classes, star ratings"""
            
            prompt = self._build_standardized_prompt(
                schema=detail_schema,
                content=content,
                content_type=content_type_hint,
                structured_data=structured_data,
                site_hints=site_hints_str,
                is_listing=False,
                field_hints=field_hints_detail
            )
            
            # Legacy prompt format kept for reference (will be removed after testing)
            compact_schema = self._compact_schema(detail_schema)
            structured_data_str = ""
            if structured_data:
                structured_data_str = f"\nStructured:{json.dumps(structured_data, separators=(',', ':'), ensure_ascii=False)}\n"
            
            # More concise prompt to save tokens - emphasize using structured data
            prompt_legacy = f"""Extract product. JSON only.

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
                    
                    # VALIDATION & RETRY LOGIC (Phase 1)
                    try:
                        import config
                        enable_validation = getattr(config, 'ENABLE_VALIDATION', True)
                        min_completeness = getattr(config, 'MIN_COMPLETENESS_SCORE', 0.5)
                        max_extraction_retries = getattr(config, 'MAX_EXTRACTION_RETRIES', 2)
                        retry_backoff = getattr(config, 'RETRY_BACKOFF_SECONDS', [2, 5])
                    except (ImportError, AttributeError):
                        enable_validation = os.getenv("ENABLE_VALIDATION", "true").lower() == "true"
                        min_completeness = float(os.getenv("MIN_COMPLETENESS_SCORE", "0.5"))
                        max_extraction_retries = int(os.getenv("MAX_EXTRACTION_RETRIES", "2"))
                        retry_backoff = [2, 5]
                    
                    if enable_validation:
                        # Auto-fix type mismatches before validation
                        product_detail = self._coerce_schema_types(product_detail, detail_schema)
                        
                        # Schema validation first
                        schema_valid, schema_errors = self._validate_against_schema(product_detail, detail_schema)
                        nested_issues = self._validate_nested_structure(product_detail, detail_schema)
                        all_schema_errors = schema_errors + nested_issues
                        
                        # Calculate completeness
                        completeness_score, missing_required, missing_optional = self._calculate_completeness_score(product_detail, detail_schema)
                        
                        # Track failed fields for this URL
                        if normalized_url not in self._retry_field_tracker:
                            self._retry_field_tracker[normalized_url] = set()
                        
                        # Filter out fields that failed 2x already (persistent failures)
                        # Filter persistent failures by what's actually STILL missing in final response
                        tracked_failures = self._retry_field_tracker.get(normalized_url, set())
                        persistent_failures = []
                        for field in tracked_failures:
                            # Check if field is STILL null/empty in final response
                            value = self._get_nested_field(product_detail, field)
                            # Only mark as persistent if truly missing (not empty dict/array for optional fields)
                            is_missing = (
                                value is None or
                                (isinstance(value, str) and value.strip() == '') or
                                (isinstance(value, dict) and len(value) == 0 and field not in ['additional_info']) or  # Empty dict for additional_info is valid
                                (isinstance(value, list) and len(value) == 0 and 'colors' not in field and 'sizes' not in field)  # Empty arrays for variants are valid
                            )
                            if is_missing:
                                persistent_failures.append(field)
                        
                        missing_required_filtered = [f for f in missing_required if f not in persistent_failures]
                        missing_optional_filtered = [f for f in missing_optional if f not in persistent_failures]
                        
                        # Don't adjust completeness score - use the one from _calculate_completeness_score()
                        # The score already accounts for what's populated vs missing
                        # Persistent failures filtering only affects which fields we retry for
                        
                        # Determine if retry is needed
                        needs_retry = False
                        retry_reason = ""
                        
                        if all_schema_errors:
                            needs_retry = True
                            retry_reason = f"Schema structure errors: {', '.join(all_schema_errors[:3])}"
                        elif completeness_score < min_completeness:
                            needs_retry = True
                            retry_reason = f"Low completeness ({completeness_score:.1%} < {min_completeness:.1%})"
                        
                        # Retry logic
                        if needs_retry and attempt < max_retries - 1:
                            # Check if we've already retried this page enough times
                            validation_retry_count = getattr(self, '_validation_retry_count', {}).get(normalized_url, 0)
                            if validation_retry_count >= max_extraction_retries:
                                # Max validation retries reached, accept what we have
                                print(f"  ⚠ Max validation retries reached, accepting current result")
                            else:
                                # Generate enhanced retry prompt
                                html_preview = content[:2000] if len(content) > 2000 else content
                                enhanced_prompt = self._generate_enhanced_retry_prompt(
                                    prompt,
                                    missing_required_filtered + missing_optional_filtered,
                                    detail_schema,
                                    html_preview,
                                    all_schema_errors
                                )
                                
                                # Update prompt for retry
                                prompt = enhanced_prompt
                                
                                # Mark failed fields for tracking
                                for field in missing_required_filtered + missing_optional_filtered:
                                    if field in persistent_failures:
                                        # Already failed once, mark as persistent
                                        print(f"  ⚠ Field '{field}' failed 2x, assuming not on page")
                                    else:
                                        self._retry_field_tracker[normalized_url].add(field)
                                
                                # Track validation retry count
                                if not hasattr(self, '_validation_retry_count'):
                                    self._validation_retry_count = {}
                                self._validation_retry_count[normalized_url] = validation_retry_count + 1
                                
                                # Use backoff from config
                                backoff_time = retry_backoff[min(validation_retry_count, len(retry_backoff) - 1)]
                                print(f"  ⚠ {retry_reason}. Retrying extraction after {backoff_time}s...")
                                await asyncio.sleep(backoff_time)
                                
                                # Continue to retry (don't break)
                                continue
                        
                        # Add metadata to product
                        product_detail['_metadata'] = {
                            'extraction_quality': 'high' if completeness_score > 0.7 else 'medium' if completeness_score > 0.5 else 'low',
                            'completeness_score': round(completeness_score, 3),
                            'missing_fields': {
                                'required': missing_required_filtered,
                                'optional': missing_optional_filtered,
                                'persistent': list(persistent_failures)
                            },
                            'retry_count': attempt + 1,
                            'validation_retry_count': getattr(self, '_validation_retry_count', {}).get(normalized_url, 0),
                            'model_used': self.model_name,
                            'schema_valid': schema_valid,
                            'schema_errors': all_schema_errors
                        }
                        
                        # Log persistent failures if any
                        if persistent_failures:
                            print(f"  ℹ️  Fields not found after 2 attempts: {list(persistent_failures)}")
                        
                        # If completeness is very low, save to failed products with actionable error message
                        if completeness_score < 0.5:
                            missing_count = len(missing_required_filtered) + len(missing_optional_filtered)
                            try:
                                import config
                                failed_file = getattr(config, 'FAILED_PRODUCTS_FILE', 'failed_products.json')
                                failed_products = []
                                if os.path.exists(failed_file):
                                    with open(failed_file, 'r', encoding='utf-8') as f:
                                        failed_products = json.load(f)
                                
                                # Build actionable failure reason
                                failure_reasons = []
                                if missing_required_filtered:
                                    failure_reasons.append(f"Missing {len(missing_required_filtered)} required fields: {', '.join(missing_required_filtered[:5])}")
                                if all_schema_errors:
                                    failure_reasons.append(f"Schema structure errors: {len(all_schema_errors)}")
                                
                                possible_causes = []
                                if 'price' in str(missing_required_filtered).lower():
                                    possible_causes.append("(1) Price data in JavaScript not HTML - enable EXTRACT_JS_PRODUCT_DATA")
                                if 'variant' in str(missing_required_filtered).lower() or 'color' in str(missing_required_filtered).lower():
                                    possible_causes.append("(2) Variants use non-standard structure - check site structure analysis")
                                if 'image' in str(missing_required_filtered).lower():
                                    possible_causes.append("(3) Images loaded via lazy loading/AJAX - check image gallery handling")
                                if not possible_causes:
                                    possible_causes.append("(1) Data in JavaScript not HTML, (2) Site uses non-standard structure, (3) Product page is actually category page")
                                
                                failed_products.append({
                                    'url': normalized_url,
                                    'completeness_score': completeness_score,
                                    'missing_fields': {
                                        'required': missing_required_filtered,
                                        'optional': missing_optional_filtered,
                                        'persistent': list(persistent_failures)
                                    },
                                    'schema_errors': all_schema_errors,
                                    'failure_reason': ' | '.join(failure_reasons),
                                    'possible_causes': possible_causes,
                                    'suggestion': f"Enable DEBUG_MODE and check {failed_file} for details",
                                    'extracted_data': product_detail
                                })
                                
                                with open(failed_file, 'w', encoding='utf-8') as f:
                                    json.dump(failed_products, f, indent=2, ensure_ascii=False)
                                
                                print(f"  ⚠ Low completeness ({completeness_score:.1%}, {missing_count} fields missing)")
                                print(f"     Failure: {failure_reasons[0] if failure_reasons else 'Low field population'}")
                                print(f"     Possible causes: {possible_causes[0] if possible_causes else 'Unknown'}")
                                print(f"     Saved to {failed_file} for manual review. Enable DEBUG_MODE for details.")
                            except Exception as save_error:
                                print(f"  ⚠ Could not save failed product: {save_error}")
                                print(f"     Extraction failed: {missing_count} fields null after {getattr(self, '_validation_retry_count', {}).get(normalized_url, 0)} retries.")
                                print(f"     Missing: {', '.join((missing_required_filtered + missing_optional_filtered)[:5])}")
                                print(f"     Enable DEBUG_MODE for detailed analysis.")
                    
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

            # If we exhausted retries without success, fail cleanly with actionable error message
            if not isinstance(product_detail, dict):
                error_msg = f"Failed to extract product detail after {max_retries} attempts"
                if last_error:
                    error_msg += f". Last error: {last_error}"
                
                # Add actionable suggestions
                suggestions = []
                if 'timeout' in str(last_error).lower():
                    suggestions.append("(1) Page too large - reduce DETAIL_HTML_MAX_LENGTH or enable two-pass strategy")
                    suggestions.append("(2) Slow site - increase PAGE_LOAD_TIMEOUT")
                elif 'quota' in str(last_error).lower() or '429' in str(last_error):
                    suggestions.append("(1) API quota exceeded - check GEMINI_API_KEY usage")
                    suggestions.append("(2) Rate limited - reduce MAX_CONCURRENT_PRODUCTS")
                else:
                    suggestions.append("(1) Enable DEBUG_MODE to see what HTML was sent to AI")
                    suggestions.append("(2) Check if site uses JavaScript-rendered content - enable EXTRACT_JS_PRODUCT_DATA")
                    suggestions.append("(3) Verify URL is actually a product page - check confidence score")
                
                if suggestions:
                    error_msg += f"\nPossible solutions: {'; '.join(suggestions[:3])}"
                
                raise ValueError(error_msg)
            
            # Cache the result
            self.scraped_products[normalized_url] = product_detail
            
            # DEBUG MODE OUTPUT (Phase 4)
            try:
                import config
                debug_mode = getattr(config, 'DEBUG_MODE', False)
                debug_output_dir = getattr(config, 'DEBUG_OUTPUT_DIR', 'debug_output/')
            except (ImportError, AttributeError):
                debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
                debug_output_dir = os.getenv("DEBUG_OUTPUT_DIR", "debug_output/")
            
            if debug_mode:
                import hashlib
                os.makedirs(debug_output_dir, exist_ok=True)
                page_id = hashlib.md5(normalized_url.encode()).hexdigest()[:8]
                
                try:
                    import config
                    save_html = getattr(config, 'DEBUG_SAVE_HTML', True)
                    save_prompts = getattr(config, 'DEBUG_SAVE_PROMPTS', True)
                    save_responses = getattr(config, 'DEBUG_SAVE_RESPONSES', True)
                    save_filtered = getattr(config, 'DEBUG_SAVE_FILTERED_HTML', True)
                    save_structured = getattr(config, 'DEBUG_SAVE_STRUCTURED_DATA', True)
                    verbose_logging = getattr(config, 'DEBUG_VERBOSE_LOGGING', True)
                except (ImportError, AttributeError):
                    save_html = True
                    save_prompts = True
                    save_responses = True
                    save_filtered = True
                    save_structured = True
                    verbose_logging = True
                
                # Get cached content for debug output
                cache_key = f"detail_{normalized_url}"
                filtered_html_debug = ""
                structured_data_debug = {}
                if cache_key in self._filtered_content_cache:
                    _, structured_data_debug = self._filtered_content_cache[cache_key]
                if hasattr(self, '_filtered_html_cache') and cache_key in self._filtered_html_cache:
                    filtered_html_debug = self._filtered_html_cache[cache_key]
                
                if save_html and 'html' in locals():
                    with open(f"{debug_output_dir}/{page_id}_original.html", "w", encoding="utf-8") as f:
                        f.write(html)
                
                if save_filtered and filtered_html_debug:
                    with open(f"{debug_output_dir}/{page_id}_filtered.html", "w", encoding="utf-8") as f:
                        f.write(filtered_html_debug)
                
                if save_prompts and 'prompt' in locals():
                    with open(f"{debug_output_dir}/{page_id}_prompt.txt", "w", encoding="utf-8") as f:
                        f.write(f"URL: {normalized_url}\n\n{prompt}")
                
                if save_responses:
                    with open(f"{debug_output_dir}/{page_id}_response.json", "w", encoding="utf-8") as f:
                        json.dump(product_detail, f, indent=2, ensure_ascii=False)
                
                if save_structured and structured_data_debug:
                    with open(f"{debug_output_dir}/{page_id}_structured.json", "w", encoding="utf-8") as f:
                        json.dump(structured_data_debug, f, indent=2, ensure_ascii=False)
                
                if verbose_logging:
                    completeness = product_detail.get('_metadata', {}).get('completeness_score', 0)
                    missing_fields = product_detail.get('_metadata', {}).get('missing_fields', {})
                    print(f"\n{'='*80}")
                    print(f"DEBUG: Processing {normalized_url}")
                    print(f"Page ID: {page_id}")
                    if 'html' in locals():
                        print(f"Original HTML length: {len(html):,}")
                    if filtered_html_debug:
                        print(f"Filtered HTML length: {len(filtered_html_debug):,}")
                    print(f"Structured data found: {len(structured_data_debug)} items")
                    print(f"Completeness score: {completeness:.1%}")
                    if missing_fields:
                        req = missing_fields.get('required', [])
                        opt = missing_fields.get('optional', [])
                        if req or opt:
                            print(f"Missing fields: {len(req)} required, {len(opt)} optional")
                            if req:
                                print(f"  Required: {', '.join(req[:5])}{'...' if len(req) > 5 else ''}")
                    print(f"Debug files saved to: {debug_output_dir}/{page_id}_*")
                    print(f"{'='*80}\n")
            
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
        
        # Site Structure Analysis (Phase 3) - analyze 3 sample products
        try:
            import config
            analyze_enabled = getattr(config, 'ANALYZE_SITE_STRUCTURE', True)
        except (ImportError, AttributeError):
            analyze_enabled = os.getenv("ANALYZE_SITE_STRUCTURE", "true").lower() == "true"
        
        if analyze_enabled and len(product_urls) >= 1:
            # Select 3 sample URLs: first, middle, last
            sample_indices = [0]
            if len(product_urls) > 1:
                sample_indices.append(len(product_urls) // 2)
            if len(product_urls) > 2:
                sample_indices.append(len(product_urls) - 1)
            
            sample_urls = [product_urls[i] for i in sample_indices if i < len(product_urls)]
            self.site_hints = await self.analyze_site_structure(sample_urls)
            if self.site_hints:
                print(f"✓ Site structure analysis complete - hints will be used in extraction prompts")
        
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
        
        # Generate debug report if debug mode enabled
        try:
            import config
            debug_mode = getattr(config, 'DEBUG_MODE', False)
        except (ImportError, AttributeError):
            debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
        
        if debug_mode:
            self.generate_debug_report(all_products)
        
        return all_products
    
    async def analyze_site_structure(self, sample_urls: List[str]) -> dict:
        """
        Analyze sample product pages to detect site-specific patterns.
        Uses multi-sample analysis (3 products) and merges hints by taking most common patterns.
        
        Args:
            sample_urls: List of sample product URLs to analyze (should be 3: first, middle, last)
            
        Returns:
            Dictionary of hints to inject into AI prompts
        """
        if not sample_urls:
            return {}
        
        # Check cache first
        from urllib.parse import urlparse
        domain = urlparse(sample_urls[0]).netloc if sample_urls else ""
        
        try:
            import config
            cache_file = getattr(config, 'SITE_HINTS_CACHE_FILE', 'site_hints_cache.json')
            analyze_enabled = getattr(config, 'ANALYZE_SITE_STRUCTURE', True)
        except (ImportError, AttributeError):
            cache_file = os.getenv("SITE_HINTS_CACHE_FILE", "site_hints_cache.json")
            analyze_enabled = os.getenv("ANALYZE_SITE_STRUCTURE", "true").lower() == "true"
        
        if not analyze_enabled:
            return {}
        
        # Load cache
        cache = {}
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                    if domain in cache:
                        print(f"✓ Using cached site hints for {domain}")
                        return cache[domain]
            except Exception as e:
                print(f"⚠ Could not load site hints cache: {e}")
        
        print(f"🔍 Analyzing site structure from {len(sample_urls)} sample product(s)...")
        
        all_hints = []
        
        # Analyze each sample URL
        for url in sample_urls[:3]:  # Max 3 samples
            try:
                html = await self.scrape_page(url)
                soup = BeautifulSoup(html, 'html.parser')
                
                hints = {
                    'has_schema_org': bool(soup.find(attrs={'itemtype': re.compile(r'schema\.org/Product', re.I)})),
                    'price_pattern': [],
                    'variant_method': None,
                    'image_strategy': [],
                    'sku_location': [],
                    'stock_indicators': [],
                    'description_location': [],
                    'review_patterns': [],
                    'spec_table_format': None,
                    'currency': None,
                }
                
                # Detect price patterns
                if soup.find(attrs={'data-price': True}):
                    hints['price_pattern'].append("data-price attribute")
                if soup.find(class_=re.compile(r'\bprice\b', re.I)):
                    hints['price_pattern'].append("class containing 'price'")
                if soup.find('meta', attrs={'property': 'product:price:amount'}):
                    hints['price_pattern'].append("OpenGraph meta tag")
                # Check JSON-LD for price
                json_ld_scripts = soup.find_all('script', type='application/ld+json')
                for script in json_ld_scripts:
                    try:
                        data = json.loads(script.string)
                        if isinstance(data, dict) and ('price' in data or 'offers' in data):
                            hints['price_pattern'].append("JSON-LD structured data")
                            break
                    except:
                        pass
                
                # Detect variant method
                if soup.find('select', attrs={'name': re.compile(r'variant|size|color', re.I)}):
                    hints['variant_method'] = "select dropdowns"
                elif soup.find_all(attrs={'data-variant': True}) or soup.find_all(attrs={'data-colour': True}):
                    hints['variant_method'] = "data-variant/data-colour attributes"
                elif soup.find_all(class_=re.compile(r'variant.*button|option.*button', re.I)):
                    hints['variant_method'] = "button groups"
                
                # Detect image strategy
                if soup.find_all(attrs={'srcset': True}):
                    hints['image_strategy'].append("srcset attribute")
                if soup.find_all(attrs={'data-src': True}):
                    hints['image_strategy'].append("data-src lazy loading")
                if soup.find_all(attrs={'data-image': True}):
                    hints['image_strategy'].append("data-image attribute")
                gallery_containers = soup.select('[class*="gallery"], [id*="gallery"], [class*="carousel"]')
                if gallery_containers:
                    hints['image_strategy'].append("image gallery container")
                
                # Detect SKU location
                if soup.find(attrs={'data-sku': True}):
                    hints['sku_location'].append("data-sku attribute")
                if soup.find(attrs={'data-product-id': True}):
                    hints['sku_location'].append("data-product-id attribute")
                if soup.find(attrs={'data-code': True}):
                    hints['sku_location'].append("data-code attribute")
                if soup.find('meta', attrs={'property': 'product:retailer_item_id'}):
                    hints['sku_location'].append("meta tag")
                
                # Detect stock indicators
                if soup.find(attrs={'data-stock': True}):
                    hints['stock_indicators'].append("data-stock attribute")
                if soup.find(attrs={'itemprop': 'availability'}):
                    hints['stock_indicators'].append("schema.org availability")
                stock_text = soup.get_text()
                if re.search(r'in\s+stock|out\s+of\s+stock|available|unavailable', stock_text, re.I):
                    hints['stock_indicators'].append("text patterns")
                
                # Detect description location
                if soup.find('meta', attrs={'name': 'description'}):
                    hints['description_location'].append("meta description tag")
                if soup.find(attrs={'itemprop': 'description'}):
                    hints['description_location'].append("itemprop='description'")
                desc_divs = soup.select('[class*="description"], [id*="description"]')
                if desc_divs:
                    hints['description_location'].append("description div classes")
                
                # Detect review patterns
                if soup.find(attrs={'itemtype': re.compile(r'schema\.org/AggregateRating', re.I)}):
                    hints['review_patterns'].append("schema.org AggregateRating")
                review_containers = soup.select('[class*="review"], [id*="review"]')
                if review_containers:
                    hints['review_patterns'].append("review container classes")
                
                # Detect spec table format
                if soup.find('table'):
                    hints['spec_table_format'] = "HTML tables"
                elif soup.find_all('dl'):
                    hints['spec_table_format'] = "definition lists"
                else:
                    hints['spec_table_format'] = "div-based"
                
                # Detect currency
                price_text = soup.get_text()
                if '£' in price_text or 'GBP' in price_text:
                    hints['currency'] = "GBP"
                elif '$' in price_text or 'USD' in price_text:
                    hints['currency'] = "USD"
                elif '€' in price_text or 'EUR' in price_text:
                    hints['currency'] = "EUR"
                
                all_hints.append(hints)
                
            except Exception as e:
                print(f"  ⚠ Error analyzing {url}: {e}")
                continue
        
        if not all_hints:
            return {}
        
        # Merge hints by taking most common patterns
        merged_hints = {
            'has_schema_org': sum(h.get('has_schema_org', False) for h in all_hints) >= len(all_hints) / 2,
            'price_pattern': [],
            'variant_method': None,
            'image_strategy': [],
            'sku_location': [],
            'stock_indicators': [],
            'description_location': [],
            'review_patterns': [],
            'spec_table_format': None,
            'currency': None,
            'confidence': 'high'
        }
        
        # Count occurrences of each pattern
        price_patterns_count = {}
        variant_methods_count = {}
        image_strategies_count = {}
        sku_locations_count = {}
        stock_indicators_count = {}
        description_locations_count = {}
        review_patterns_count = {}
        spec_formats_count = {}
        currencies_count = {}
        
        for hints in all_hints:
            for pattern in hints.get('price_pattern', []):
                price_patterns_count[pattern] = price_patterns_count.get(pattern, 0) + 1
            if hints.get('variant_method'):
                variant_methods_count[hints['variant_method']] = variant_methods_count.get(hints['variant_method'], 0) + 1
            for strategy in hints.get('image_strategy', []):
                image_strategies_count[strategy] = image_strategies_count.get(strategy, 0) + 1
            for location in hints.get('sku_location', []):
                sku_locations_count[location] = sku_locations_count.get(location, 0) + 1
            for indicator in hints.get('stock_indicators', []):
                stock_indicators_count[indicator] = stock_indicators_count.get(indicator, 0) + 1
            for location in hints.get('description_location', []):
                description_locations_count[location] = description_locations_count.get(location, 0) + 1
            for pattern in hints.get('review_patterns', []):
                review_patterns_count[pattern] = review_patterns_count.get(pattern, 0) + 1
            if hints.get('spec_table_format'):
                spec_formats_count[hints['spec_table_format']] = spec_formats_count.get(hints['spec_table_format'], 0) + 1
            if hints.get('currency'):
                currencies_count[hints['currency']] = currencies_count.get(hints['currency'], 0) + 1
        
        # Take most common patterns (appears in at least 50% of samples)
        threshold = len(all_hints) / 2
        merged_hints['price_pattern'] = [p for p, count in price_patterns_count.items() if count >= threshold]
        merged_hints['variant_method'] = max(variant_methods_count.items(), key=lambda x: x[1])[0] if variant_methods_count else None
        merged_hints['image_strategy'] = [s for s, count in image_strategies_count.items() if count >= threshold]
        merged_hints['sku_location'] = [l for l, count in sku_locations_count.items() if count >= threshold]
        merged_hints['stock_indicators'] = [i for i, count in stock_indicators_count.items() if count >= threshold]
        merged_hints['description_location'] = [l for l, count in description_locations_count.items() if count >= threshold]
        merged_hints['review_patterns'] = [p for p, count in review_patterns_count.items() if count >= threshold]
        merged_hints['spec_table_format'] = max(spec_formats_count.items(), key=lambda x: x[1])[0] if spec_formats_count else None
        merged_hints['currency'] = max(currencies_count.items(), key=lambda x: x[1])[0] if currencies_count else None
        
        # Check confidence - if patterns conflict significantly, mark as low confidence
        conflicting_patterns = 0
        if len(set(h.get('has_schema_org', False) for h in all_hints)) > 1:
            conflicting_patterns += 1
        if len(set(h.get('variant_method') for h in all_hints if h.get('variant_method'))) > 1:
            conflicting_patterns += 1
        
        if conflicting_patterns > 0:
            merged_hints['confidence'] = 'low'
            print(f"  ⚠ Site patterns conflict - using generic hints (confidence: low)")
        else:
            print(f"  ✓ Site structure analyzed (confidence: {merged_hints['confidence']})")
        
        # Save to cache
        cache[domain] = merged_hints
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"  ⚠ Could not save site hints cache: {e}")
        
        return merged_hints
    
    def generate_debug_report(self, products: List[Dict], output_file: str = None) -> str:
        """
        Generate comprehensive HTML debug report showing extraction success rates and issues.
        
        Args:
            products: List of scraped products with _metadata
            output_file: Optional path for report file (defaults to debug_output/summary.html)
            
        Returns:
            Path to generated report file
        """
        try:
            import config
            debug_output_dir = getattr(config, 'DEBUG_OUTPUT_DIR', 'debug_output/')
        except (ImportError, AttributeError):
            debug_output_dir = os.getenv("DEBUG_OUTPUT_DIR", "debug_output/")
        
        if output_file is None:
            output_file = os.path.join(debug_output_dir, "summary.html")
        
        os.makedirs(debug_output_dir, exist_ok=True)
        
        # Collect statistics
        total_products = len(products)
        if total_products == 0:
            html_content = """
            <!DOCTYPE html>
            <html>
            <head><title>Debug Report - No Products</title></head>
            <body><h1>No products scraped</h1></body>
            </html>
            """
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(html_content)
            return output_file
        
        # Calculate statistics
        completeness_scores = []
        field_success = {}  # field_name -> (success_count, total_count)
        missing_fields_count = {}  # field_name -> count
        quality_distribution = {'high': 0, 'medium': 0, 'low': 0}
        retry_counts = []
        models_used = {}
        
        for product in products:
            metadata = product.get('_metadata', {})
            completeness = metadata.get('completeness_score', 0)
            completeness_scores.append(completeness)
            
            quality = metadata.get('extraction_quality', 'unknown')
            if quality in quality_distribution:
                quality_distribution[quality] += 1
            
            retry_count = metadata.get('retry_count', 0)
            retry_counts.append(retry_count)
            
            model = metadata.get('model_used', 'unknown')
            models_used[model] = models_used.get(model, 0) + 1
            
            missing_fields = metadata.get('missing_fields', {})
            required_missing = missing_fields.get('required', [])
            optional_missing = missing_fields.get('optional', [])
            
            # Track field success rates
            all_fields = set(product.keys()) - {'_metadata', 'url'}
            for field in all_fields:
                if field not in field_success:
                    field_success[field] = [0, 0]
                field_success[field][1] += 1
                if product.get(field) is not None and product.get(field) != "" and product.get(field) != []:
                    field_success[field][0] += 1
            
            # Track missing fields
            for field in required_missing + optional_missing:
                missing_fields_count[field] = missing_fields_count.get(field, 0) + 1
        
        avg_completeness = sum(completeness_scores) / len(completeness_scores) if completeness_scores else 0
        avg_retries = sum(retry_counts) / len(retry_counts) if retry_counts else 0
        
        # Build HTML report
        html_parts = []
        html_parts.append("""<!DOCTYPE html>
<html>
<head>
    <title>Scraper Debug Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }
        h2 { color: #555; margin-top: 30px; border-bottom: 2px solid #ddd; padding-bottom: 5px; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }
        .stat-card { background: #f9f9f9; padding: 15px; border-radius: 5px; border-left: 4px solid #4CAF50; }
        .stat-value { font-size: 2em; font-weight: bold; color: #4CAF50; }
        .stat-label { color: #666; font-size: 0.9em; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background: #4CAF50; color: white; }
        tr:hover { background: #f5f5f5; }
        .success { color: #4CAF50; font-weight: bold; }
        .warning { color: #ff9800; font-weight: bold; }
        .error { color: #f44336; font-weight: bold; }
        .progress-bar { background: #e0e0e0; height: 20px; border-radius: 10px; overflow: hidden; }
        .progress-fill { height: 100%; background: #4CAF50; transition: width 0.3s; }
        a { color: #4CAF50; text-decoration: none; }
        a:hover { text-decoration: underline; }
        .product-row { cursor: pointer; }
        .product-details { display: none; padding: 10px; background: #f9f9f9; margin-top: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Scraper Debug Report</h1>
        <p>Generated: """ + str(asyncio.get_event_loop().time() if hasattr(asyncio, 'get_event_loop') else 'N/A') + """</p>
        
        <h2>📊 Summary Statistics</h2>
        <div class="stats">
            <div class="stat-card">
                <div class="stat-value">""" + str(total_products) + """</div>
                <div class="stat-label">Total Products</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + f"{avg_completeness:.1%}" + """</div>
                <div class="stat-label">Avg Completeness</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + f"{avg_retries:.1f}" + """</div>
                <div class="stat-label">Avg Retries</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + str(quality_distribution['high']) + """</div>
                <div class="stat-label">High Quality</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + str(quality_distribution['medium']) + """</div>
                <div class="stat-label">Medium Quality</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">""" + str(quality_distribution['low']) + """</div>
                <div class="stat-label">Low Quality</div>
            </div>
        </div>
        
        <h2>📈 Field Success Rates</h2>
        <table>
            <tr><th>Field</th><th>Success Rate</th><th>Success Count</th><th>Total</th></tr>""")
        
        # Sort fields by success rate
        field_stats = []
        for field, (success, total) in field_success.items():
            rate = success / total if total > 0 else 0
            field_stats.append((field, rate, success, total))
        field_stats.sort(key=lambda x: x[1])  # Sort by success rate (lowest first)
        
        for field, rate, success, total in field_stats:
            rate_class = "success" if rate > 0.8 else "warning" if rate > 0.5 else "error"
            html_parts.append(f"""
            <tr>
                <td><strong>{field}</strong></td>
                <td class="{rate_class}">{rate:.1%}</td>
                <td>{success}</td>
                <td>{total}</td>
            </tr>""")
        
        html_parts.append("""
        </table>
        
        <h2>❌ Most Commonly Missing Fields</h2>
        <table>
            <tr><th>Field</th><th>Missing Count</th><th>% of Products</th></tr>""")
        
        # Sort by missing count
        missing_sorted = sorted(missing_fields_count.items(), key=lambda x: x[1], reverse=True)[:20]
        for field, count in missing_sorted:
            pct = (count / total_products) * 100
            html_parts.append(f"""
            <tr>
                <td><strong>{field}</strong></td>
                <td>{count}</td>
                <td>{pct:.1f}%</td>
            </tr>""")
        
        html_parts.append(f"""
        </table>
        
        <h2>🤖 Models Used</h2>
        <table>
            <tr><th>Model</th><th>Usage Count</th><th>% of Products</th></tr>""")
        
        for model, count in models_used.items():
            pct = (count / total_products) * 100
            html_parts.append(f"""
            <tr>
                <td><strong>{model}</strong></td>
                <td>{count}</td>
                <td>{pct:.1f}%</td>
            </tr>""")
        
        html_parts.append("""
        </table>
        
        <h2>📦 Product Details</h2>
        <table>
            <tr>
                <th>URL</th>
                <th>Completeness</th>
                <th>Quality</th>
                <th>Retries</th>
                <th>Missing Fields</th>
                <th>Model</th>
            </tr>""")
        
        # Sort products by completeness (lowest first for easier debugging)
        products_sorted = sorted(products, key=lambda p: p.get('_metadata', {}).get('completeness_score', 1.0))
        
        for product in products_sorted:
            url = product.get('url', 'N/A')
            metadata = product.get('_metadata', {})
            completeness = metadata.get('completeness_score', 0)
            quality = metadata.get('extraction_quality', 'unknown')
            retries = metadata.get('retry_count', 0)
            model = metadata.get('model_used', 'unknown')
            missing = metadata.get('missing_fields', {})
            missing_req = len(missing.get('required', []))
            missing_opt = len(missing.get('optional', []))
            
            quality_class = "success" if quality == 'high' else "warning" if quality == 'medium' else "error"
            completeness_class = "success" if completeness > 0.7 else "warning" if completeness > 0.5 else "error"
            
            # Get page ID for debug file links
            import hashlib
            page_id = hashlib.md5(str(url).encode()).hexdigest()[:8]
            debug_link = f'<a href="{page_id}_response.json" target="_blank">View Debug Files</a>'
            
            html_parts.append(f"""
            <tr class="product-row" onclick="toggleDetails('{page_id}')">
                <td><a href="{url}" target="_blank">{url[:50]}...</a></td>
                <td class="{completeness_class}">{completeness:.1%}</td>
                <td class="{quality_class}">{quality}</td>
                <td>{retries}</td>
                <td>{missing_req} req, {missing_opt} opt</td>
                <td>{model}</td>
            </tr>
            <tr id="details-{page_id}" style="display:none;">
                <td colspan="6">
                    <div class="product-details">
                        <strong>Missing Required:</strong> {', '.join(missing.get('required', [])[:10])}<br>
                        <strong>Missing Optional:</strong> {', '.join(missing.get('optional', [])[:10])}<br>
                        <strong>Schema Errors:</strong> {len(metadata.get('schema_errors', []))}<br>
                        {debug_link}
                    </div>
                </td>
            </tr>""")
        
        html_parts.append("""
        </table>
    </div>
    <script>
        function toggleDetails(pageId) {
            const details = document.getElementById('details-' + pageId);
            details.style.display = details.style.display === 'none' ? 'table-row' : 'none';
        }
    </script>
</body>
</html>""")
        
        html_content = ''.join(html_parts)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"\n{'='*60}")
        print(f"✓ Debug report generated: {output_file}")
        print(f"{'='*60}\n")
        
        return output_file


def validate_config(config):
    """
    Validate configuration settings and warn about potential issues.
    
    Args:
        config: Config module or object
    """
    warnings = []
    
    try:
        max_retries = getattr(config, 'MAX_EXTRACTION_RETRIES', 2)
        if max_retries > 3:
            warnings.append(f"MAX_EXTRACTION_RETRIES ({max_retries}) > 3 may cause excessive API usage")
        
        detail_max_length = getattr(config, 'DETAIL_HTML_MAX_LENGTH', 50000)
        if detail_max_length > 60000:
            warnings.append(f"DETAIL_HTML_MAX_LENGTH ({detail_max_length}) may exceed Gemini token limits")
        
        max_tokens = getattr(config, 'MAX_TOKENS_PER_REQUEST', 30000)
        if max_tokens > 50000:
            warnings.append(f"MAX_TOKENS_PER_REQUEST ({max_tokens}) is very high - may cause API timeouts")
        
        min_completeness = getattr(config, 'MIN_COMPLETENESS_SCORE', 0.5)
        if min_completeness < 0.3:
            warnings.append(f"MIN_COMPLETENESS_SCORE ({min_completeness}) is very low - may accept poor extractions")
        elif min_completeness > 0.9:
            warnings.append(f"MIN_COMPLETENESS_SCORE ({min_completeness}) is very high - may retry excessively")
        
        if warnings:
            print("\n⚠ Configuration Warnings:")
            for warning in warnings:
                print(f"  • {warning}")
            print()
    except Exception as e:
        print(f"⚠ Could not validate config: {e}")


# Example usage
async def main():
    # Import configuration
    try:
        import config
        # Validate configuration
        validate_config(config)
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
            
            # Generate debug report if debug mode enabled
            try:
                debug_mode = getattr(config, 'DEBUG_MODE', False)
            except (ImportError, AttributeError):
                debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
            
            if debug_mode:
                scraper.generate_debug_report(products)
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
        
        # Generate debug report if debug mode enabled (for full mode, already done in scrape_all_products_with_details)
        if config.SCRAPING_MODE == "listing_only":
            try:
                debug_mode = getattr(config, 'DEBUG_MODE', False)
            except (ImportError, AttributeError):
                debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
            
            if debug_mode:
                scraper.generate_debug_report(products)
        
        print(f"{'=' * 60}")
        
    finally:
        # Always close browser
        await scraper.close_browser()


if __name__ == "__main__":
    asyncio.run(main())