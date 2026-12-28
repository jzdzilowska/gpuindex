"""Map source-specific GPU names to one canonical name per model.

Only names actually seen in source data belong here. A name not in the
map passes through unchanged, so nothing is silently merged.
"""

# source name -> canonical name. Vast.ai names were read from its offers API
# on 2026-12-26.
VAST_ALIASES = {
    "H100 SXM": "H100 SXM",
    "H100 PCIE": "H100 PCIe",
    "H100 NVL": "H100 NVL",
    "H200": "H200",
    "H200 NVL": "H200 NVL",
    "B200": "B200",
    "B300": "B300",
    "A100 SXM4": "A100 SXM4",
    "A100 PCIE": "A100 PCIe",
    "L40S": "L40S",
    "L40": "L40",
    "RTX 5090": "RTX 5090",
    "RTX 4090": "RTX 4090",
    "RTX 3090": "RTX 3090",
}

# The models the index tracks by default, as Vast.ai spells them.
DEFAULT_VAST_MODELS = list(VAST_ALIASES)


def canonical(raw: str, aliases: dict = VAST_ALIASES) -> str:
    return aliases.get(raw.strip(), raw.strip())
