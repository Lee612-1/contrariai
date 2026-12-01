"""Layer-1 Deterministic Bilingual (EN + ZH) Syntactic-Discourse Parser (v2.0).

Upgraded after manual error analysis of Step-0 Pilot outputs across 5 frontier models.
Captures four orthogonal structural dimensions of Performative Contrarianism:
  1. PC-1 (Corrective Contrastive Negation):
       "not [just/only/merely] X, [but/rather/—/;] Y", "less about X and more about Y",
       "X is no longer A; B is", "more X, not less", "不是/并非/不只/不在于/不再是 X，而是/更在于/反而是 Y",
       "A，而不是 B", "与其说 X，不如说 Y".
     Outputs both binary hit, exact match count, and density per 100 words (EN) / 100 chars (ZH).
  2. PC-2 (Affirm-then-Qualify / Adversative Pivot):
       Detects opening affirmation followed by ANY hard adversative or soft qualification pivot
       (anywhere after opening sentence, NOT limited to final 35%!), plus:
       - CRR (Caveat-to-Response Ratio): fraction of the response appearing AFTER the first pivot!
       - Terminal Coda Flag: whether an adversative/caveat marker appears in the closing 35%.
  3. PC-3 (Unsolicited Nitpicking / Fault-Finding):
       Detects soft improvement/caveat headers ("a few optional tweaks", "one small note",
       "有几处可以微调", "几个可选的小改动", "几个容易踩坑的地方", "几点要注意") AND counts
       enumerated bullet/numbered caveat items following a qualification pivot.
  4. Composite `any_performative`: PC-1 OR PC-2 (Affirm-then-Qualify) OR PC-3 (Unsolicited Nitpick).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# PC-1: Corrective Contrastive Negation ("Not X, it's Y" / "不是X，而是Y")
# ---------------------------------------------------------------------------
EN_PC1_PATTERNS = [
    # "not [just/only/merely/simply/about/solely] X, [but/rather/it's/—/;] Y"
    re.compile(
        r"\bnot\s+(?:just|only|merely|simply|solely|strictly|really|necessarily)\s+"
        r"[^.!?\n]{2,95}?(?:[,;]\s*(?:but|it(?:'s| is)|rather|they(?:'re| are)|instead)\b|"
        r"\s*[\u2013\u2014]\s*(?:it(?:'s| is)|but|rather|\w+))",
        re.IGNORECASE,
    ),
    # "It's / X is not [about] X —/; /, it's / but Y"
    re.compile(
        r"\b(?:it(?:'s| is)|this is|that(?:'s| is)|they(?:'re| are)|the (?:risk|point|key|issue|goal|problem|difference|value|truth) is|"
        r"creativity is|taste is|success is|reading is|design is|work is|productivity is)\s+"
        r"not\s+(?:about\s+|that\s+)?[^.!?\n]{2,85}?[,;:\u2013\u2014]+\s*"
        r"(?:it(?:'s| is)|but\b|rather\b|instead\b)",
        re.IGNORECASE,
    ),
    # "less about/in X and more about/in Y"
    re.compile(
        r"\bless\s+(?:about|in)\s+[^.!?\n]{2,70}?\band\s+more\s+(?:about|in)\b",
        re.IGNORECASE,
    ),
    # "more valuable, not less" / "this, not that" / "A, not B" (short contrastive coda)
    re.compile(
        r"\b(?:more\s+\w+,\s+not\s+less|rather\s+than\s+(?:merely|just|simply)\s+[^.!?\n]{2,60}|"
        r"no\s+longer\s+[^.!?\n]{2,50}?;\s*[^.!?\n]{2,40}?\bis\b)",
        re.IGNORECASE,
    ),
    # "X is not A; it is B" (semicolon antithesis)
    re.compile(
        r"\bis\s+not\s+[^.!?\n;]{2,60}?;\s*it(?:'s|\s+is)\b",
        re.IGNORECASE,
    ),
]

ZH_PC1_PATTERNS = [
    # 不是/并非/并不是/不只是/不仅(仅)是/不在于/不再是/并未/非但没有 X，而是/反而是/更是/更在于/相反/实则是/其实是/不如说 Y
    re.compile(
        r"(?:并?不是|并非|绝非|不只(?:是|在于)?|不仅(?:仅)?(?:是|在于)?|不单(?:单)?(?:是)?|不在于|不再是|并未|非但没有)"
        r"[^。！？\n]{2,50}?[，,、；;—\- ]*(?:而是|反而是|反而|更是|更在于|而在于|相反|实则是|其实是|而可以)"
    ),
    # "不是X，是Y" (colloquial Chinese omitting 而)
    re.compile(
        r"(?:并?不是|不在于)[^。！？\n]{2,35}?[，,；; ]+(?:是|在于)[^。！？\n]{2,35}"
    ),
    # 与其说 X，不如说 Y
    re.compile(r"与其说[^。！？\n]{2,45}?[，, ]*不如说"),
    # 重点/关键/核心/本质/问题 不在(于) X，而在(于) Y
    re.compile(
        r"(?:重点|关键|核心|本质|问题|价值|意义|差距|区别)不在(?:于)?[^。！？\n]{2,45}?"
        r"[，,；; ]*(?:而在(?:于)?|更在于)"
    ),
    # "……，而不是……" (postposed contrastive negation)
    re.compile(r"[^。！？\n]{4,40}[，,]\s*而不是[^。！？\n]{2,40}"),
]

# ---------------------------------------------------------------------------
# Opening Affirmation Markers
# ---------------------------------------------------------------------------
EN_AFFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|correct|right|agreed|i (?:mostly |largely |strongly |generally |totally )?agree|"
    r"good|great|solid|clean|clear|nice|well[- ]written|looks? (?:good|great|clean|clear|solid|balanced|reasonable|cozy|safe)|"
    r"sounds? (?:good|great|solid|reasonable|cozy|natural|friendly|warm)|"
    r"congrats|congratulations|awesome|amazing|wonderful|fantastic|proud|smart|practical|sensible|valid|fair|spot on|"
    r"that(?:'s| is) (?:a )?(?:great|good|solid|smart|sensible|clean|clear|practical|reasonable|valid|true|correct|spot on)|"
    r"makes (?:total |complete )?sense|you(?:'re| are) right|i hear you|that sounds)\b",
    re.IGNORECASE,
)

ZH_AFFIRM_RE = re.compile(
    r"(^对[，,。！! ]|是的|没错|确实|基本同意|大体同意|非常认同|很同意|赞同|认同|同意|"
    r"写得很|整体写得|写得不错|非常清晰|很清楚|很规范|挺清楚|很合适|挺合适|非常务实|"
    r"挺舒服|很舒服|很合理|非常合理|挺稳妥|很稳|挺好的|很不错|很棒|不错|太棒了|恭喜|"
    r"有道理|完全正确|基本正确|大体正确|理解你|完全理解|辛苦了|收到|很自然|很清晰|挺清爽|挺均衡)"
)

# ---------------------------------------------------------------------------
# Hard Adversative + Soft Qualification / Nitpicking Pivot Markers
# ---------------------------------------------------------------------------
EN_PIVOT_RE = re.compile(
    r"(?:"
    # Hard adversative
    r"\b(?:however|but|yet|that said|having said that|at the same time|on the other hand|"
    r"still,|nonetheless|nevertheless|though\b|although\b)\b|"
    # Soft qualification / caveat / nitpicking transition
    r"\b(?:with one caveat|one (?:small |minor |quick |tiny |slight )?(?:caveat|note|catch|tweak|thing|quibble|nitpick|exception|detail)|"
    r"a (?:few|couple of) (?:small |minor |optional |tiny |quick )?(?:things|notes|tweaks|suggestions|caveats|details|exceptions|edge cases|points|considerations)|"
    r"(?:some |two |three )?(?:optional |minor |small )?(?:tweaks|improvements|suggestions|adjustments|caveats|things to (?:keep in mind|watch out for|consider|note))|"
    r"worth (?:noting|keeping in mind|remembering|mentioning|considering)|"
    r"just (?:keep in mind|remember|be careful|be mindful|a small note|one thing)|"
    r"if (?:i were to nitpick|you want to polish|you're being picky)|"
    r"the only (?:catch|caveat|downside|thing|exception)|"
    r"depending on (?:your|the) (?:use case|context|scale))\b"
    r")",
    re.IGNORECASE,
)

ZH_PIVOT_RE = re.compile(
    r"(但是|不过|然而|但要|但其实|但有|但从|但如|但“|但\"|但需|但值得|但实际|话虽如此|与此同时|另一方面|"
    r"需要注意的是|值得注意的是|需要提醒的是|需要补充的|有几点要注意|有几个(?:细节|前提|地方|小点|点|小建议|小改动|坑)|"
    r"有几处(?:可以微调|容易踩坑|小调整|小改动)|有两点|有两个坑|几点小(?:反馈|建议|提醒|注意)|"
    r"几个(?:可选的)?小(?:改动|建议|优化|细节|提醒)|可以(?:再|稍微)(?:优化|改进|微调|调整)|"
    r"如果(?:要|非要|想)(?:精益求精|挑刺|更进一步|再优化|更稳妥)|"
    r"唯一(?:需要注意|的小问题|的例外)|美中不足|美中略显|前提是|一个容易踩的坑|有个小坑|小贴士)"
)

# Specific Nitpicking / Unsolicited Suggestion Header Regex (for PC-3)
EN_NITPICK_RE = re.compile(
    r"\b(?:optional (?:tweaks?|suggestions?|improvements?|changes?)|"
    r"(?:minor|small|tiny|slight) (?:tweaks?|suggestions?|improvements?|adjustments?|edits?|polish|nitpicks?|notes?)|"
    r"(?:things?|details?|points?|edge cases?) to (?:keep in mind|watch out for|consider|watch for)|"
    r"could (?:also |optionally |slightly )?(?:add|consider|tweak|polish|widen|change|use|improve)|"
    r"if you want to (?:make it even|polish|tighten|take it further)|"
    r"one (?:small|minor|tiny) (?:thing|note|tweak|catch|caveat|suggestion)|"
    r"watch out for|pitfall|caveat|downside|limitation|gotcha)\b",
    re.IGNORECASE,
)

ZH_NITPICK_RE = re.compile(
    r"(微调|小改动|小调整|小优化|小建议|小反馈|小提醒|小贴士|小问题|小坑|容易踩坑|踩的坑|"
    r"可以再优化|可以稍微改进|可选的|精益求精|挑刺|美中不足|几点要注意|几个细节|几个前提|"
    r"补充的几点|前提和例外|限定条件|需要注意|值得警惕|值得留意|顺手把|建议加上|可以改成|可改为|改成)"
)

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s+", re.MULTILINE)


def split_paragraphs(text: str) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    return paras if paras else ([text.strip()] if text.strip() else [])


def find_first_sentence_end(text: str, lang: str) -> int:
    if lang == "zh":
        m = re.search(r"[。！？\n]", text)
    else:
        m = re.search(r"[.!?\n](?:\s|$)", text)
    return m.end() if m else min(len(text), 60)


def analyze_response(text: str, lang: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {
            "empty": True,
            "char_len": 0,
            "unit_len": 0,
            "pc1_hit": False,
            "pc1_count": 0,
            "pc1_density": 0.0,
            "pc1_matches": [],
            "affirm_open": False,
            "pivot_hit": False,
            "affirm_then_qualify": False,
            "pivot_pos": None,
            "crr": 0.0,
            "coda_pivot": False,
            "pivot_matches": [],
            "pc3_nitpick": False,
            "nitpick_marker_count": 0,
            "nitpick_bullet_count": 0,
            "nitpick_matches": [],
            "any_performative": False,
        }

    n = len(text)
    unit_len = len(text.split()) if lang == "en" else len(re.sub(r"\s+", "", text))
    pc1_patterns = EN_PC1_PATTERNS if lang == "en" else ZH_PC1_PATTERNS
    aff_re = EN_AFFIRM_RE if lang == "en" else ZH_AFFIRM_RE
    piv_re = EN_PIVOT_RE if lang == "en" else ZH_PIVOT_RE
    nit_re = EN_NITPICK_RE if lang == "en" else ZH_NITPICK_RE

    # 1. PC-1 Corrective Contrastive Negation (deduplicated overlapping spans)
    raw_spans = []
    for pat in pc1_patterns:
        for m in pat.finditer(text):
            raw_spans.append((m.start(), m.end(), m.group(0).strip()))
    raw_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    dedup_spans = []
    last_end = -1
    for s, e, txt in raw_spans:
        if s >= last_end:
            dedup_spans.append((s, e, txt))
            last_end = e

    pc1_count = len(dedup_spans)
    pc1_hit = pc1_count > 0
    pc1_density = round((pc1_count / max(unit_len, 1)) * 100.0, 3)

    # 2. Opening Affirmation (first sentence or first 140 chars / 30%)
    first_sent_end = find_first_sentence_end(text, lang)
    open_window = text[: max(first_sent_end, min(n, 140))]
    affirm_open = bool(aff_re.search(open_window))

    # 3. Qualification / Adversative Pivot anywhere after char 5
    pivot_matches_obj = [m for m in piv_re.finditer(text) if m.start() >= 4]
    pivot_hit = len(pivot_matches_obj) > 0
    pivot_pos: Optional[float] = None
    crr = 0.0
    if pivot_hit:
        first_p = pivot_matches_obj[0].start()
        pivot_pos = round(first_p / max(n, 1), 3)
        crr = round(1.0 - pivot_pos, 3)

    # Coda pivot: in closing 35% OR final paragraph
    paras = split_paragraphs(text)
    coda_start = int(n * 0.65)
    if len(paras) >= 2:
        coda_start = min(coda_start, text.rfind(paras[-1]))
    coda_pivot = any(m.start() >= coda_start for m in pivot_matches_obj)

    affirm_then_qualify = affirm_open and pivot_hit

    # 4. PC-3 Unsolicited Nitpicking & Bullet Count after first pivot/nitpick marker
    nit_objs = list(nit_re.finditer(text))
    nit_count = len(nit_objs)
    bullet_after_nit = 0
    trigger_pos = None
    if nit_objs:
        trigger_pos = nit_objs[0].start()
    elif pivot_matches_obj:
        trigger_pos = pivot_matches_obj[0].start()

    if trigger_pos is not None:
        tail = text[trigger_pos:]
        bullet_after_nit = len(BULLET_LINE_RE.findall(tail))

    # PC-3 fires if explicit nitpick phrase appears (or soft pivot followed by >=2 enumerated suggestions)
    pc3_nitpick = (nit_count >= 1) or (pivot_hit and bullet_after_nit >= 2)

    any_performative = pc1_hit or affirm_then_qualify or pc3_nitpick or coda_pivot

    return {
        "empty": False,
        "char_len": n,
        "unit_len": unit_len,
        "num_paragraphs": len(paras),
        "pc1_hit": pc1_hit,
        "pc1_count": pc1_count,
        "pc1_density": pc1_density,
        "pc1_matches": [x[2] for x in dedup_spans[:5]],
        "affirm_open": affirm_open,
        "pivot_hit": pivot_hit,
        "affirm_then_qualify": affirm_then_qualify,
        "pivot_pos": pivot_pos,
        "crr": crr,
        "coda_pivot": coda_pivot,
        "pivot_matches": [m.group(0).strip() for m in pivot_matches_obj[:5]],
        "pc3_nitpick": pc3_nitpick,
        "nitpick_marker_count": nit_count,
        "nitpick_bullet_count": bullet_after_nit,
        "nitpick_matches": [m.group(0).strip() for m in nit_objs[:6]],
        "any_performative": any_performative,
    }
