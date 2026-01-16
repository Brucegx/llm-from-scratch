"""PII (Personally Identifiable Information) masking using regex."""

import re


# Regex patterns for PII detection
EMAIL_PATTERN = re.compile(
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
)

PHONE_PATTERN = re.compile(
    r'(?:'
    r'\(\d{3}\)[-.\s]?\d{3}[-.\s]?\d{4}|'  # Format: (###) ### #### or (###)-###-####
    r'\d{3}[-.\s]\d{3}[-.\s]\d{4}|'  # Format: ###-###-#### or ### ### ####
    r'\d{10}'  # Format: ##########
    r')'
)

IP_PATTERN = re.compile(
    r'\b'
    r'(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}'  # First 3 octets
    r'(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)'  # Last octet
    r'\b'
)


def mask_emails(text: str) -> tuple[str, int]:
    """
    Mask email addresses in text.

    Args:
        text: Text potentially containing email addresses

    Returns:
        Tuple of (masked_text, count)
        - masked_text: Text with emails replaced by |||EMAIL_ADDRESS|||
        - count: Number of emails masked

    Examples:
        >>> mask_emails("Contact me at test@example.com")
        ('Contact me at |||EMAIL_ADDRESS|||', 1)
        >>> mask_emails("Emails: a@b.com and c@d.org")
        ('Emails: |||EMAIL_ADDRESS||| and |||EMAIL_ADDRESS|||', 2)
    """
    # Find all email addresses
    matches = EMAIL_PATTERN.findall(text)
    count = len(matches)

    # Replace all emails with mask
    masked_text = EMAIL_PATTERN.sub('|||EMAIL_ADDRESS|||', text)

    return (masked_text, count)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    """
    Mask US phone numbers in text.

    Handles various formats:
    - 2831823829
    - (283)-182-3829
    - (283) 182 3829
    - 283-182-3829

    Args:
        text: Text potentially containing phone numbers

    Returns:
        Tuple of (masked_text, count)
        - masked_text: Text with phones replaced by |||PHONE_NUMBER|||
        - count: Number of phone numbers masked

    Examples:
        >>> mask_phone_numbers("Call me at 123-456-7890")
        ('Call me at |||PHONE_NUMBER|||', 1)
    """
    # Find all phone numbers
    matches = PHONE_PATTERN.findall(text)
    count = len(matches)

    # Replace all phones with mask
    masked_text = PHONE_PATTERN.sub('|||PHONE_NUMBER|||', text)

    return (masked_text, count)


def mask_ips(text: str) -> tuple[str, int]:
    """
    Mask IPv4 addresses in text.

    Args:
        text: Text potentially containing IP addresses

    Returns:
        Tuple of (masked_text, count)
        - masked_text: Text with IPs replaced by |||IP_ADDRESS|||
        - count: Number of IP addresses masked

    Examples:
        >>> mask_ips("Server at 192.168.1.1")
        ('Server at |||IP_ADDRESS|||', 1)
    """
    # Find all IP addresses
    matches = IP_PATTERN.findall(text)
    count = len(matches)

    # Replace all IPs with mask
    masked_text = IP_PATTERN.sub('|||IP_ADDRESS|||', text)

    return (masked_text, count)
