CITATION_REGEX = re.compile(
    r"\*\*Source:\*\*\s*(?P<book>.+?),\s*\*\*Jild\s*\(Vol\):\*\*\s*(?P<jild>.+?),\s*\*\*Safa\s*\(Page\):\*\*\s*(?P<safa>[^\n\*]+)",
    re.IGNORECASE,
)