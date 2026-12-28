"""ClinicalTrials.gov: industry trials that stopped early."""
import json
from datetime import datetime

from ..market import NY
from ..models import Article
from .base import fetch, make_id

URL = "https://clinicaltrials.gov/api/v2/studies"
# The newest changes to company-sponsored trials that did not run to the end.
PARAMS = {
    "pageSize": "100",
    "sort": "LastUpdatePostDate:desc",
    "filter.overallStatus": "TERMINATED|SUSPENDED|WITHDRAWN",
    "filter.advanced": "AREA[LeadSponsorClass]INDUSTRY",
    "fields": "NCTId,BriefTitle,OverallStatus,WhyStopped,LeadSponsorName,LastUpdatePostDate,"
              "Phase,Condition,BriefSummary",
}


def _article(study: dict) -> Article:
    """One trial, written out as a short article."""
    # The registry splits a trial into modules, and leaves out those with nothing in them.
    modules = study["protocolSection"]
    trial_id = modules["identificationModule"]["nctId"]
    status = modules["statusModule"]
    updated = status["lastUpdatePostDateStruct"]["date"]
    sponsor = modules["sponsorCollaboratorsModule"]["leadSponsor"]["name"]
    phases = ", ".join(modules.get("designModule", {}).get("phases", []))
    conditions = ", ".join(modules.get("conditionsModule", {}).get("conditions", []))

    body = (
        f"Sponsor: {sponsor}. Status: {status['overallStatus']}. "
        f"Reason given: {status.get('whyStopped', 'none')}. "
        f"Phase: {phases or 'not stated'}. "
        f"Conditions: {conditions}. "
        f"Registry entry updated {updated}; the trial may have stopped earlier than that. "
        f"{modules.get('descriptionModule', {}).get('briefSummary', '')}")
    return Article(
        id=make_id("trials", f"{trial_id}|{status['overallStatus']}"), source="trials",
        url=f"https://clinicaltrials.gov/study/{trial_id}",
        title=f"{sponsor}: {modules['identificationModule']['briefTitle']}", body=body,
        published=datetime.fromisoformat(updated).replace(tzinfo=NY))  # only a date is given


def parse(data: bytes) -> list[Article]:
    return [_article(study) for study in json.loads(data)["studies"]]


def pull(env: dict[str, str]) -> list[Article]:
    return parse(fetch(URL, params=PARAMS))


def full_text(article: Article, env: dict[str, str]) -> str:
    return article.body  # the registry entry is already complete
