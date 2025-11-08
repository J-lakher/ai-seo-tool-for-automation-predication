# utils/serp_utils.py
import requests
from typing import Dict, List

def serper_search(q: str, serper_key: str, gl: str = "us", hl: str = "en") -> Dict:
    if not serper_key:
        return {}
    r = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
        json={"q": q, "gl": gl, "hl": hl},
        timeout=25,
    )
    r.raise_for_status()
    return r.json()

def get_organic(result: Dict) -> List[Dict]:
    return result.get("organic", []) if result else []

def get_related(result: Dict) -> List[str]:
    rs = result.get("relatedSearches", []) if result else []
    return [x.get("query","") for x in rs if x.get("query")]

def get_paa(result: Dict) -> List[str]:
    paa = result.get("peopleAlsoAsk", []) if result else []
    return [x.get("question","") for x in paa if x.get("question")]
