"""ClinicalTrials.gov: industry trials that stopped early."""
import json
from datetime import datetime

from ..market import NY
from ..models import Article
from .base import fetch, make_id

URL = "https://clinicaltrials.gov/api/v2/studies"
PARAMS = {
    "pageSize": "100",
    "sort": "LastUpdatePostDate:desc",
    "filter.overallStatus": "TERMINATED|SUSPENDED|WITHDRAWN",
    "filter.advanced": "AREA[LeadSponsorClass]INDUSTRY",
    "fields": "NCTId,BriefTitle,OverallStatus,WhyStopped,LeadSponsorName,LastUpdatePostDate,"
              "Phase,Condition,BriefSummary",
}


def parse(data: bytes) -> list[Article]:
    out = []
    for study in json.loads(data)["studies"]:
        p = study["protocolSection"]
        nct = p["identificationModule"]["nctId"]
        status = p["statusModule"]
        day = status["lastUpdatePostDateStruct"]["date"]
        sponsor = p["sponsorCollaboratorsModule"]["leadSponsor"]["name"]
        body = (
            f"Sponsor: {sponsor}. Status: {status['overallStatus']}. "
            f"Reason given: {status.get('whyStopped', 'none')}. "
            f"Phase: {', '.join(p.get('designModule', {}).get('phases', [])) or 'not stated'}. "
            f"Conditions: {', '.join(p.get('conditionsModule', {}).get('conditions', []))}. "
            f"Registry entry updated {day}; the trial may have stopped earlier than that. "
            f"{p.get('descriptionModule', {}).get('briefSummary', '')}")
        out.append(Article(
            id=make_id("trials", f"{nct}|{status['overallStatus']}"), source="trials",
            url=f"https://clinicaltrials.gov/study/{nct}",
            title=f"{sponsor}: {p['identificationModule']['briefTitle']}", body=body,
            published=datetime.fromisoformat(day).replace(tzinfo=NY)))  # only a date is given
    return out


def pull(env: dict[str, str]) -> list[Article]:
    return parse(fetch(URL, params=PARAMS))


def full_text(article: Article, env: dict[str, str]) -> str:
    return article.body
