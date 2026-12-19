"""Curated catalog of distinct country avatars for WorldPeace players."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


def _flag_from_code(code: str) -> str:
    """Convert a 2-letter uppercase ISO 3166-1 alpha-2 code into its Unicode flag emoji."""
    upper = code.strip().upper()
    if len(upper) != 2 or not upper.isalpha():
        raise ValueError(f"Invalid ISO-2 country code: {code!r}")
    return chr(0x1F1E6 + ord(upper[0]) - ord("A")) + chr(0x1F1E6 + ord(upper[1]) - ord("A"))


class Country(BaseModel):
    """Immutable country avatar descriptor."""

    model_config = ConfigDict(frozen=True)

    code: str
    name: str
    flag: str


_RAW_COUNTRIES: tuple[tuple[str, str], ...] = (
    # All 17 countries appearing in reference videos MMjpej5Bcpo & z3s3cQkxaTo
    ("GG", "Guernsey"),
    ("MN", "Mongolia"),
    ("KG", "Kyrgyzstan"),
    ("LK", "Sri Lanka"),
    ("AZ", "Azerbaijan"),
    ("NO", "Norway"),
    ("IS", "Iceland"),
    ("MU", "Mauritius"),
    ("CH", "Switzerland"),
    ("SA", "Saudi Arabia"),
    ("GB", "United Kingdom"),
    ("VU", "Vanuatu"),
    ("RO", "Romania"),
    ("BN", "Brunei"),
    ("KM", "Comoros"),
    ("LV", "Latvia"),
    ("TD", "Chad"),
    # Additional curated global countries (>= 60 total)
    ("US", "United States"),
    ("CA", "Canada"),
    ("MX", "Mexico"),
    ("BR", "Brazil"),
    ("AR", "Argentina"),
    ("CL", "Chile"),
    ("CO", "Colombia"),
    ("PE", "Peru"),
    ("FR", "France"),
    ("DE", "Germany"),
    ("IT", "Italy"),
    ("ES", "Spain"),
    ("PT", "Portugal"),
    ("NL", "Netherlands"),
    ("BE", "Belgium"),
    ("AT", "Austria"),
    ("SE", "Sweden"),
    ("FI", "Finland"),
    ("DK", "Denmark"),
    ("IE", "Ireland"),
    ("PL", "Poland"),
    ("UA", "Ukraine"),
    ("CZ", "Czechia"),
    ("GR", "Greece"),
    ("TR", "Turkey"),
    ("EG", "Egypt"),
    ("ZA", "South Africa"),
    ("NG", "Nigeria"),
    ("KE", "Kenya"),
    ("IN", "India"),
    ("JP", "Japan"),
    ("KR", "South Korea"),
    ("CN", "China"),
    ("TW", "Taiwan"),
    ("VN", "Vietnam"),
    ("TH", "Thailand"),
    ("ID", "Indonesia"),
    ("PH", "Philippines"),
    ("MY", "Malaysia"),
    ("SG", "Singapore"),
    ("AU", "Australia"),
    ("NZ", "New Zealand"),
    ("AE", "United Arab Emirates"),
    ("IL", "Israel"),
)

COUNTRIES: tuple[Country, ...] = tuple(
    Country(code=code, name=name, flag=_flag_from_code(code))
    for code, name in _RAW_COUNTRIES
)

COUNTRY_BY_CODE: dict[str, Country] = {country.code: country for country in COUNTRIES}


def get_country(code: str) -> Country | None:
    """Look up a country by ISO-2 code (case-insensitive, whitespace-trimmed)."""
    if not isinstance(code, str):
        return None
    normalized = code.strip().upper()
    return COUNTRY_BY_CODE.get(normalized)


def list_countries() -> list[Country]:
    """Return all supported country avatars in catalog order."""
    return list(COUNTRIES)
