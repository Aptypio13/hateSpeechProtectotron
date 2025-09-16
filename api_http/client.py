import logging
import requests
import json
from typing import Optional, Dict, Any

from requests import Response

logger = logging.getLogger(__name__)

def post(
    url: str,
    data: str = None,
    auth_header: str = 'Authorization',
    header_token: Optional[str] = None,
    token_type: str = 'Bearer',
) -> Optional[requests.Response]:
    """
    Sends a universal POST request with flexible authentication and data types.

    Args:
        url (str): The base URL of the API endpoint.
        payload (dict, optional): The data to send in the request body.
        header_token (str, optional): The token for header-based authentication.
        token_type (str, optional): The type of the header token (e.g., 'Bearer').
        url_key (str, optional): The API key for URL-based authentication.
        is_json (bool, optional): If True, sends data as JSON. Otherwise, as form-urlencoded.

    Returns:
        requests.Response: The response object on success, or None on failure.
    """
    headers = {
        'Content-Type': 'application/json'
    }

    # Handle header-based authentication
    if header_token:
        headers[auth_header] = f'{token_type} {header_token}'

    # Handle URL-based authentication
    try:
        logger.info(f"Attempting to send POST request to URL: {url}")

        # Send request based on payload type
        response = requests.post(url, data=data, headers=headers)
        response.raise_for_status()

        logger.info("Request successful. Response body:")
        try:
            pretty_json = json.dumps(response.json(), indent=4)
            logger.info(pretty_json)
        except json.JSONDecodeError:
            logger.warning("Response was not valid JSON. Logging as plain text.")
            logger.info(response.text)

        return response

    except requests.exceptions.HTTPError as http_err:
        logger.error(f"HTTP Error: {http_err}")
        logger.error(f"Server response: {http_err.response.text}")
        return None

    except requests.exceptions.RequestException as req_err:
        logger.error(f"Request Error: {req_err}")
        return None
