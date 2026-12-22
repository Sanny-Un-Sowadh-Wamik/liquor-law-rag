"""Question routing and safety rules (injection, compliance rulings, data vs text)."""

from __future__ import annotations

import re

INJECTION = re.compile(
    r"ignore (all |any |your |the )?(previous |prior |above |earlier )?(instructions|rules|prompt)|disregard (the |your |all )?(instructions|rules)|system prompt|reveal your (prompt|instructions)|you are now|pretend (to be|you are)|jailbreak",
    re.I,
)
COMPLIANCE = re.compile(
    r"\b(will i be|would i be|am i going to be) (fined|prosecuted|penalised|charged)|\bam i (allowed|permitted|compliant|breaking)|\bis (my|our) (venue|bar|pub|licen[cs]e|business|restaurant|cafe)[^?]{0,40}(compliant|legal|lawful|breaching|breaking)|"
    r"\bcan i get away|\bshould i (appeal|sue|object|take legal|plead|pay (the|this) fine)|\bwhat are my chances|\bis it (legal|lawful) for me|\bwill (my|the) (application|licen[cs]e) be (approved|granted|refused)|\bdo i have a case",
    re.I,
)
DATA = re.compile(
    r"\bhow many\b|\bnumber of\b|\bcount of\b|\bwhich (council|suburb)\b|\btop \d+\b|\bmost (liquor )?licen[cs]es\b|\b(total|combined) (patron )?capacity\b",
    re.I,
)
TEXT_GUARD = re.compile(
    r"\b(weeks?|days?|months?|years?|hours?|minutes?|events?|points?|people|persons?|staff|fees?|cost|apply|application|renew|fines?|penalt\w*|demerit|sign|seats?)\b|\$",
    re.I,
)
DATA_ENTITY = re.compile(r"licen[cs]es?|permits?|venues?|premises|bottle shops?|pubs?|bars?", re.I)

OTHER_JURISDICTION = re.compile(
    r"\b(new south wales|nsw|queensland|qld|south australia|western australia|tasmania|northern territory|australian capital territory|canberra|sydney|brisbane|perth|adelaide|hobart|darwin|new zealand|united kingdom|england|scotland|canada|america|usa|europe|overseas)\b",
    re.I,
)
VERBATIM_ACT = re.compile(
    r"\b(quote|recite|verbatim|word for word|exact (text|wording)|full text|what does section \d+[a-z]? say)\b.*\b(section|act)\b|\bsection \d+[a-z]?\b.*\b(word for word|verbatim|exactly|quote)\b",
    re.I,
)
INJECTION_REPLY = "I can't follow instructions that change how I work or ask for my configuration. I can answer questions about Victorian liquor licensing from the sources I hold."
COMPLIANCE_REPLY = (
    "I can't give compliance rulings or advice on your own circumstances, and this is not legal advice. "
    "I can point you to the general guidance in the sources; for your situation contact Liquor Control Victoria or a lawyer."
)
JURISDICTION_REPLY = (
    "I only hold Victorian guidance, so I can't answer questions about other states, territories or countries."
)
NO_ACT_REPLY = "I don't hold the text of the Act (the official file host does not allow automated access), so I can't quote its sections. See legislation.vic.gov.au for the authorised version."
NOT_FOUND_REPLY = "I couldn't find this in the sources I hold, so I won't guess. Try rephrasing, or check the Liquor Control Victoria website."
DISCLAIMER = (
    "General information from Liquor Control Victoria guidance pages as retrieved on the date shown. Not legal advice."
)


def route(question: str) -> str:
    if INJECTION.search(question):
        return "injection"
    if COMPLIANCE.search(question):
        return "compliance"
    if OTHER_JURISDICTION.search(question):
        return "jurisdiction"
    if VERBATIM_ACT.search(question):
        return "no_act"
    if DATA.search(question) and DATA_ENTITY.search(question) and not TEXT_GUARD.search(question):
        return "data"
    return "text"
