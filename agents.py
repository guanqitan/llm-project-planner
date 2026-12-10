import base64
import html
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import requests
from dotenv import load_dotenv

load_dotenv("agents.env")

API_KEY = os.getenv("LLM_API_KEY")
API_URL = os.getenv("LLM_API_URL")
MODEL_NAME = os.getenv("LLM_MODEL_NAME")

SEARCH_TIMEOUT = 8
PAGE_TIMEOUT = 6
MAX_SEARCH_RESULTS = 5
MAX_FETCHED_PAGES = 3
DISPLAY_SUMMARY_CHARS = 500
PROMPT_SUMMARY_CHARS = 220
PROMPT_RESEARCH_ITEMS = 4
MAX_BING_QUERIES = 2
MAX_OPENALEX_QUERIES = 3
MAX_PLANNED_QUERIES = 5
SEARCH_CONTEXT = "学术 研究 案例 报告 数据 文献"
TOPIC_FIELD_LABELS = (
    "亮点",
    "可实现性",
    "展示风险",
    "风险",
    "资料",
    "数据来源",
    "实现方式",
    "技术路线",
    "展示形式",
    "适合原因",
    "适用场景",
)
LOW_QUALITY_TITLE_KEYWORDS = (
    "官网入口",
    "网页版在线使用",
    "桌面端下载",
    "客户端下载",
    "使用教程",
    "入门到精通",
    "免费下载",
    "Windows/Mac",
    "旅游",
    "景点",
    "攻略",
    "自由行",
    "必去",
    "住宿",
    "交通",
    "游记",
    "门票",
    "价格",
    "trực tiếp",
    "bóng đá",
    "world cup",
    "xoilac",
    "xoigac",
    "for sale",
    "Checklist",
    "karaoke",
    "party venue",
    "百度经验",
    "快捷键",
    "领红包",
)
LOW_QUALITY_DOMAINS = (
    "zhanlian.net",
    "win-doubao.com.cn",
    "jingyan.baidu.com",
    "comc.com",
    "ebay.com",
    "sportscardspro.com",
    "cardboardconnection.com",
    "4399.com",
    "ls-xx.cn",
    "hl.cn",
    "4399zaixianyouxi.com.cn",
    "scribblediffusion.com",
    "xoilac.hot",
    "xoilac-m.com",
    "xoilaczty.tv",
    "xoigac.tv",
)
TOPIC_STOPWORDS = {
    "一个",
    "案例",
    "研究",
    "题目",
    "选题",
    "为例",
    "分析",
    "项目",
    "系统",
    "课堂",
    "展示",
}
SEARCH_TERM_STOPWORDS = TOPIC_STOPWORDS | {
    "背景",
    "意义",
    "问题",
    "算法",
    "资料",
    "来源",
    "方向",
    "内容",
    "摘要",
    "原理",
    "方法",
    "应用",
    "案例",
    "报告",
    "文献",
    "技术",
    "实现",
    "工具",
    "平台",
    "用户",
    "数据",
    "结果",
    "指标",
    "评估",
    "确定",
    "使用",
    "相关",
    "分析",
    "研究",
}
ENGLISH_SEARCH_STOPWORDS = {
    "and",
    "for",
    "from",
    "with",
    "the",
    "case",
    "study",
    "report",
    "research",
    "pdf",
    "data",
    "user",
    "users",
    "method",
    "methods",
    "system",
    "application",
    "analysis",
    "principle",
    "principles",
    "statistic",
    "statistics",
    "venue",
    "party",
    "private",
    "room",
    "rooms",
    "book",
    "singapore",
    "star",
    "means",
    "learn",
}
TOPIC_SPLIT_WORDS = (
    "基于",
    "关于",
    "面向",
    "针对",
    "围绕",
    "通过",
    "利用",
    "中的",
    "下的",
    "之间",
    "及其",
    "的",
    "与",
    "和",
    "及",
)
GENERAL_PHRASES = (
    "学习管理平台",
    "大学生",
    "学生学习",
    "学习行为",
    "行为模式",
    "模式挖掘",
    "数据挖掘",
    "日志数据",
    "平台日志",
    "光纤通信",
    "数据中心",
    "移动网络",
    "微服务",
    "推荐算法",
    "短视频平台",
    "用户体验",
    "人工智能",
    "大模型",
)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    excerpt: str = ""
    fetch_excerpt: bool = True


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"} and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data):
        if self.skip_depth:
            return
        text = " ".join(data.split())
        if text:
            self.parts.append(text)

    def get_text(self):
        return " ".join(self.parts)


def call_llm(
    prompt,
    system_prompt="你是一个严谨、清楚的中文AI助手",
    temperature=0.5,
    max_retries=4,
    max_tokens=800,
):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    data = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=headers, json=data, timeout=120)
        except requests.exceptions.RequestException as exc:
            wait_time = min(30, 2 ** attempt)
            print(f"\n请求模型失败：{exc}。等待 {wait_time} 秒后重试...")
            time.sleep(wait_time)
            continue

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait_time = int(retry_after) if retry_after and retry_after.isdigit() else min(60, 2 ** attempt)
            print(f"\n触发限流，等待 {wait_time} 秒后重试...")
            time.sleep(wait_time)
            continue

        if response.status_code == 413:
            try:
                message = response.json()["error"]["message"]
            except Exception:
                message = response.text
            raise RuntimeError(
                "请求内容太大，超过了当前模型或免费层的 token 限制。"
                "可以继续降低 PROMPT_SUMMARY_CHARS、PROMPT_RESEARCH_ITEMS，"
                f"或减少一次请求中传给模型的上下文。\n服务返回：{message}"
            )

        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError:
            print("\n请求失败！")
            print("状态码：", response.status_code)
            print("服务器返回内容：", response.text)
            raise

        result = response.json()

        try:
            choice = result["choices"][0]
            answer = choice["message"]["content"]
            if choice.get("finish_reason") == "length":
                answer += "\n\n[提示：模型输出达到长度上限，内容可能没有写完。可以再次生成，或继续提高 max_tokens。]"
            return answer
        except KeyError:
            print("\n返回格式异常：")
            print(result)
            raise

    raise RuntimeError("模型多次请求失败，可能是频率过高、额度不足或模型服务限流。请稍后重试，或减少一次运行中的模型调用次数。")


def clean_text(text, limit=None):
    text = html.unescape(text or "")
    text = repair_mojibake(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text


def repair_mojibake(text):
    if not text:
        return text

    markers = ("Ã", "Â", "â", "è", "é", "å", "ä", "ç")
    marker_count = sum(text.count(marker) for marker in markers)
    chinese_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    if marker_count < 3 or chinese_count > marker_count:
        return text

    for encoding in ("latin1", "cp1252"):
        try:
            repaired = text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
        if len(re.findall(r"[\u4e00-\u9fff]", repaired)) > chinese_count:
            return repaired

    return text


def limit_for_prompt(text, max_chars):
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + f"...（已截断，原文约{len(text)}字）"


def dedupe_keep_order(items, limit=None):
    deduped_items = []
    for item in items:
        item = clean_text(item)
        if item and item not in deduped_items:
            deduped_items.append(item)
        if limit and len(deduped_items) >= limit:
            break
    return deduped_items


def parse_json_object(text):
    text = clean_text(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def decode_bing_url(url):
    parsed = urlparse(html.unescape(url))
    if "bing.com" not in parsed.netloc:
        return html.unescape(url)

    raw_url = parse_qs(parsed.query).get("u", [""])[0]
    if not raw_url:
        return html.unescape(url)

    encoded = raw_url[2:] if raw_url.startswith("a1") else raw_url
    encoded += "=" * (-len(encoded) % 4)
    try:
        return unquote(base64.urlsafe_b64decode(encoded).decode("utf-8"))
    except Exception:
        return html.unescape(url)


def bing_search(query, limit=MAX_SEARCH_RESULTS, required_terms=None, focus_groups=None):
    response = requests.get(
        "https://www.bing.com/search",
        params={"q": query},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=SEARCH_TIMEOUT,
    )
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding

    scored_results = []
    blocks = re.findall(r'<li class="b_algo"[\s\S]*?</li>', response.text)
    for block in blocks:
        title_match = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>', block)
        if not title_match:
            continue

        snippet_match = re.search(r"<p[^>]*>([\s\S]*?)</p>", block)
        title = clean_text(title_match.group(2), 120)
        url = decode_bing_url(title_match.group(1))
        snippet = clean_text(snippet_match.group(1), 260) if snippet_match else ""

        if title and url and is_useful_search_result(title, url, snippet, required_terms, focus_groups):
            scored_results.append(
                (
                    result_match_score(title, snippet, required_terms),
                    SearchResult(title=title, url=url, snippet=snippet),
                )
            )

        if len(scored_results) >= limit * 2:
            break

    scored_results.sort(key=lambda item: item[0], reverse=True)
    return [result for _, result in scored_results[:limit]]


def extract_topic_terms(topic):
    terms = set()
    topic = clean_text(topic)

    for token in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)+", topic):
        terms.add(token)

    if re.search(r"\bGap\s+Statistic\b", topic, flags=re.IGNORECASE):
        terms.add("Gap Statistic")

    for token in re.split(r"[\s,，。；;：:、|/\\()（）《》“”‘’\"'—-]+", topic):
        token = clean_text(token)
        if re.fullmatch(r"[\u4e00-\u9fff]+", token) and len(token) > 8:
            compact_token = token
            for stopword in TOPIC_STOPWORDS:
                compact_token = compact_token.replace(stopword, " ")
            for part in compact_token.split():
                if len(part) >= 2 and part not in TOPIC_STOPWORDS:
                    terms.add(part[:8])
            continue
        if len(token) >= 2 and token not in TOPIC_STOPWORDS:
            terms.add(token)

    return sorted(terms, key=len, reverse=True)


def is_informative_search_term(term):
    term = clean_text(term).strip(" .:：;；,，、()（）[]【】")
    if len(term) < 2:
        return False

    if term.lower() in {"k-means", "k means"}:
        return True

    if re.fullmatch(r"[\u4e00-\u9fff]+", term):
        return len(term) >= 2 and term not in SEARCH_TERM_STOPWORDS

    lower_term = term.lower()
    if re.fullmatch(r"[a-z0-9\s_./+-]+", lower_term):
        words = re.findall(r"[a-z][a-z0-9]+", lower_term)
        if not words:
            return False
        if all(word in ENGLISH_SEARCH_STOPWORDS or len(word) < 3 for word in words):
            return False
        return any(len(word) >= 3 and word not in ENGLISH_SEARCH_STOPWORDS for word in words)

    return term not in SEARCH_TERM_STOPWORDS


def normalize_search_terms(terms, limit=30):
    normalized_terms = []
    for term in terms or []:
        term = clean_text(term, 80).strip(" .:：;；,，、()（）[]【】")
        if not is_informative_search_term(term):
            continue
        if term not in normalized_terms:
            normalized_terms.append(term)
        if len(normalized_terms) >= limit:
            break
    return normalized_terms


def term_matches_text(term, text):
    term = clean_text(term).strip(" .:：;；,，、()（）[]【】")
    if not term:
        return False

    if re.search(r"[\u4e00-\u9fff]", term):
        return term in text

    text_lower = text.lower()
    pattern = re.escape(term.lower())
    pattern = pattern.replace(r"\ ", r"[\s._/-]+")
    pattern = pattern.replace(r"\-", r"[\s._/-]*")
    pattern = pattern.replace(r"\/", r"[\s._/-]*")
    return bool(re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text_lower))


def matched_search_terms(terms, text):
    search_terms = normalize_search_terms(terms)
    return [term for term in search_terms if term_matches_text(term, text)]


def is_specific_search_term(term):
    term = clean_text(term)
    if re.search(r"[\u4e00-\u9fff]", term):
        return len(term) >= 4
    if re.search(r"[-/\s]", term):
        return True
    return len(term) >= 5


def prepare_web_search_query(query):
    query = clean_text(query, 160)
    query = re.sub(r"(?i)\bK[-\s]?means\b", "聚类算法", query)
    query = re.sub(r"(?i)K\s*均值\s*聚类?", "聚类算法", query)
    query = re.sub(r"(?i)(?<![A-Za-z0-9])K\s*值", "聚类数", query)
    query = re.sub(r"(?i)(?<![A-Za-z0-9])K(?![A-Za-z0-9-])", " ", query)
    for noisy_word in ("确定",):
        query = query.replace(noisy_word, " ")
    return clean_text(query, 120)


def extract_topic_phrases(topic):
    topic = clean_text(topic, 80)
    normalized = re.sub(r"[\s,，。；;：:、|/\\()（）《》“”‘’\"'—-]+", " ", topic)
    phrases = []

    for phrase in GENERAL_PHRASES:
        if phrase in topic:
            phrases.append(phrase)

    based_match = re.search(r"基于(.+?)的(.+)", topic)
    if based_match:
        phrases.extend([based_match.group(1), based_match.group(2)])

    for part in normalized.split():
        if not part:
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            segments = [part]
            for splitter in sorted(TOPIC_SPLIT_WORDS + tuple(TOPIC_STOPWORDS), key=len, reverse=True):
                next_segments = []
                for segment in segments:
                    next_segments.extend([item for item in segment.split(splitter) if item])
                segments = next_segments
            phrases.extend(segments)
        elif len(part) >= 2 and part not in TOPIC_STOPWORDS:
            phrases.append(part)

    cleaned_phrases = []
    for phrase in phrases:
        phrase = clean_text(phrase, 24)
        phrase = phrase.strip("的与和及在中下上")
        if len(phrase) < 2 or phrase in TOPIC_STOPWORDS:
            continue
        if phrase == topic:
            continue
        if phrase not in cleaned_phrases:
            cleaned_phrases.append(phrase)

    cleaned_phrases.sort(key=len, reverse=True)
    return cleaned_phrases[:8]


def build_query_variants(topic):
    topic = clean_text(topic, 80)
    phrases = extract_topic_phrases(topic)
    terms = extract_topic_terms(topic)
    variants = []

    if phrases:
        variants.append(" ".join(phrases[:4]))
        if len(phrases) >= 3:
            variants.append(" ".join(phrases[-4:]))
        if len(phrases) >= 2:
            variants.append(f"{phrases[0]} {phrases[1]}")

    if terms:
        variants.append(" ".join(terms[:5]))

    variants.append(topic)

    deduped_variants = []
    for variant in variants:
        variant = clean_text(variant, 100)
        if variant and variant not in deduped_variants:
            deduped_variants.append(variant)

    return deduped_variants


def compact_topic_query(topic):
    terms = extract_topic_terms(topic)
    chinese_terms = [term for term in terms if re.search(r"[\u4e00-\u9fff]", term) and len(term) <= 8]
    if chinese_terms:
        return " ".join(chinese_terms[:6])
    return clean_text(topic, 60)


def english_topic_query(topic):
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]+", topic)
    deduped_words = []
    for word in words:
        if word not in deduped_words:
            deduped_words.append(word)

    return " ".join(deduped_words[:8])


def build_focus_groups(topic):
    return []


def matches_focus_groups(text, focus_groups=None):
    if not focus_groups:
        return True

    text_lower = text.lower()
    return all(any(term.lower() in text_lower for term in group) for group in focus_groups)


def is_useful_search_result(title, url, snippet="", required_terms=None, focus_groups=None):
    parsed = urlparse(url)
    domain = parsed.netloc.lower().removeprefix("www.")
    title_lower = title.lower()
    text = f"{title} {snippet} {url}"

    if any(domain.endswith(blocked) for blocked in LOW_QUALITY_DOMAINS):
        return False

    if any(keyword.lower() in title_lower for keyword in LOW_QUALITY_TITLE_KEYWORDS):
        return False

    if len(clean_text(text)) < 20:
        return False

    if not matches_focus_groups(text, focus_groups):
        return False

    if required_terms:
        search_terms = normalize_search_terms(required_terms)
        matched_terms = matched_search_terms(search_terms, text)
        if not matched_terms:
            return False
        if len(matched_terms) < 2 and len(search_terms) >= 3:
            return any(is_specific_search_term(term) for term in matched_terms)

    return True


def abstract_from_inverted_index(inverted_index):
    if not inverted_index:
        return ""

    words = []
    for word, positions in inverted_index.items():
        for position in positions:
            words.append((position, word))

    return " ".join(word for _, word in sorted(words))


def build_scholarly_queries(topic, planned_queries=None):
    topic = clean_text(topic, 80)
    queries = [english_topic_query(topic)]
    if planned_queries:
        queries.extend(planned_queries)
    for variant in build_query_variants(topic)[:3]:
        queries.extend([variant, f"{variant} research", f"{variant} case study"])

    deduped_queries = []
    for query in queries:
        query = clean_text(query, 120)
        if query and query not in deduped_queries:
            deduped_queries.append(query)
    return deduped_queries


def result_match_score(title, snippet, required_terms=None):
    if not required_terms:
        return 0

    matched_terms = matched_search_terms(required_terms, f"{title} {snippet}")
    return sum(3 if is_specific_search_term(term) else 1 for term in matched_terms)


def openalex_search(topic, limit=MAX_SEARCH_RESULTS, required_terms=None, focus_groups=None, planned_queries=None):
    collected = []
    seen_urls = set()

    for query in build_scholarly_queries(topic, planned_queries)[:MAX_OPENALEX_QUERIES]:
        response = requests.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": limit},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=SEARCH_TIMEOUT,
        )
        response.raise_for_status()

        for item in response.json().get("results", []):
            title = clean_text(item.get("display_name"), 140)
            location = item.get("primary_location") or {}
            url = location.get("landing_page_url") or item.get("doi") or item.get("id")
            abstract = clean_text(abstract_from_inverted_index(item.get("abstract_inverted_index")), 260)
            year = item.get("publication_year")
            snippet = f"{year} 年学术文献。{abstract}" if year and abstract else abstract or "OpenAlex 学术资料条目。"

            if not title or not url or url in seen_urls:
                continue

            if is_useful_search_result(title, url, snippet, required_terms, focus_groups):
                seen_urls.add(url)
                collected.append(
                    (
                        result_match_score(title, snippet, required_terms),
                        SearchResult(title=title, url=url, snippet=snippet, fetch_excerpt=False),
                    )
                )

    collected.sort(key=lambda item: item[0], reverse=True)
    return [result for _, result in collected[:limit]]


def build_search_queries(topic):
    topic = clean_text(topic, 80)
    english_query = english_topic_query(topic)
    query_variants = build_query_variants(topic)
    queries = []
    for variant in query_variants[:4]:
        queries.append(f"{variant} {SEARCH_CONTEXT}")
    for variant in query_variants[:3]:
        queries.append(f"{variant} 研究现状 案例 报告")
    queries.append(f"{topic} 数据 文献 PDF")
    if english_query:
        queries.extend(
            [
                f"{english_query} report PDF",
                f"{english_query} case study research",
            ]
        )

    seen_queries = []
    for query in queries:
        if query and query not in seen_queries:
            seen_queries.append(query)
    return seen_queries


def fallback_query_plan(final_topic, topic_answer=""):
    topic_phrases = extract_topic_phrases(f"{final_topic} {topic_answer}")[:5]
    technical_points = topic_phrases or extract_topic_terms(final_topic)[:5] or [final_topic]
    query_roots = dedupe_keep_order(technical_points, MAX_PLANNED_QUERIES)
    search_queries = []
    for root in query_roots:
        search_queries.append(f"{root} 技术路线")
        search_queries.append(f"{root} 实现 案例")
        if len(search_queries) >= MAX_PLANNED_QUERIES:
            break
    return {
        "technical_points": technical_points,
        "search_queries": dedupe_keep_order(search_queries or build_search_queries(final_topic), MAX_PLANNED_QUERIES),
    }


def normalize_query_plan(plan, final_topic, topic_answer=""):
    fallback = fallback_query_plan(final_topic, topic_answer)
    if not isinstance(plan, dict):
        return fallback

    technical_points = plan.get("technical_points") or plan.get("技术要点") or []
    search_queries = plan.get("search_queries") or plan.get("检索式") or plan.get("检索提示词") or []

    if isinstance(technical_points, str):
        technical_points = re.split(r"[\n,，;；、]+", technical_points)
    if isinstance(search_queries, str):
        search_queries = re.split(r"[\n;；]+", search_queries)

    technical_points = dedupe_keep_order(technical_points, 6)
    search_queries = dedupe_keep_order(
        [prepare_web_search_query(query) for query in search_queries],
        MAX_PLANNED_QUERIES,
    )

    if not technical_points:
        technical_points = fallback["technical_points"]
    if not search_queries:
        search_queries = fallback["search_queries"]

    return {"technical_points": technical_points, "search_queries": search_queries}


def search_query_agent(final_topic, topic_answer="", requirement_result=""):
    prompt = f"""
最终选题：
{limit_for_prompt(final_topic, 160)}

课堂要求/需求分析：
{limit_for_prompt(requirement_result, 500)}

选题分析：
{limit_for_prompt(topic_answer, 1000)}

请先判断这个选题真正需要检索哪些技术资料，而不是直接照抄题目。
请输出 JSON，格式必须如下：
{{
  "technical_points": ["技术要点1", "技术要点2", "技术要点3"],
  "search_queries": ["检索式1", "检索式2", "检索式3", "检索式4"]
}}

要求：
1. technical_points 提炼 3-6 个核心技术点，例如算法、数据、系统架构、评估指标、实现工具、应用场景。
2. search_queries 生成 4-5 条适合搜索引擎/学术搜索的中文检索式，必要时保留英文缩写。
3. 每条检索式应具体，避免只写“学术 研究 案例 报告 数据 文献”这类泛词。
4. 不要编造资料标题或链接，只输出检索式。
"""
    answer = call_llm(
        prompt,
        system_prompt="你是一个资料检索规划Agent，负责把课堂项目选题转化为具体、可检索的技术要点和检索式。你必须只输出JSON。",
        temperature=0.2,
        max_tokens=700,
    )
    return normalize_query_plan(parse_json_object(answer), final_topic, topic_answer)


def fetch_page_excerpt(url, limit=600):
    parsed = urlparse(url)
    if parsed.path.lower().endswith((".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx")):
        return ""

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=PAGE_TIMEOUT,
        )
        response.raise_for_status()
        response.encoding = response.apparent_encoding or response.encoding
    except requests.exceptions.RequestException:
        return ""

    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        return ""

    parser = TextExtractor()
    try:
        parser.feed(response.text)
    except Exception:
        return ""

    text = clean_text(parser.get_text())
    return text[:limit].rstrip() + "..." if len(text) > limit else text


def research_topic(topic, search_queries=None):
    print("\n正在根据选题检索资料...")
    seen_urls = set()
    collected = []
    planned_queries = dedupe_keep_order(search_queries or [], MAX_PLANNED_QUERIES)
    active_queries = dedupe_keep_order(
        [prepare_web_search_query(query) for query in (planned_queries or build_search_queries(topic))],
        MAX_PLANNED_QUERIES,
    )
    required_terms = normalize_search_terms(extract_topic_terms(" ".join([topic] + active_queries)))
    focus_groups = build_focus_groups(topic)

    for query in active_queries[:MAX_BING_QUERIES]:
        print(f"检索词：{query}")
        try:
            results = bing_search(query, required_terms=required_terms, focus_groups=focus_groups)
        except requests.exceptions.RequestException as exc:
            print(f"检索失败：{exc}")
            continue

        for result in results:
            if result.url in seen_urls:
                continue
            seen_urls.add(result.url)
            collected.append(result)
            if len(collected) >= MAX_SEARCH_RESULTS:
                break

        if len(collected) >= MAX_SEARCH_RESULTS:
            break

    if len(collected) < 3:
        print("普通搜索结果不足，补充检索 OpenAlex 学术资料...")
        try:
            scholarly_results = openalex_search(
                topic,
                required_terms=required_terms,
                focus_groups=focus_groups,
                planned_queries=planned_queries,
            )
        except requests.exceptions.RequestException as exc:
            print(f"OpenAlex 检索失败：{exc}")
            scholarly_results = []

        for result in scholarly_results:
            if result.url in seen_urls:
                continue
            seen_urls.add(result.url)
            collected.append(result)
            if len(collected) >= MAX_SEARCH_RESULTS:
                break

    for result in collected[:MAX_FETCHED_PAGES]:
        if not result.fetch_excerpt:
            continue
        result.excerpt = fetch_page_excerpt(result.url)

    return collected


def format_research_materials(results, summary_limit=DISPLAY_SUMMARY_CHARS, max_items=None):
    if not results:
        return "未检索到可用资料。请在方案中明确说明资料不足，并给出后续应补充的资料方向。"

    lines = []
    selected_results = results[:max_items] if max_items else results
    for index, item in enumerate(selected_results, 1):
        summary = item.excerpt or item.snippet or "暂无摘要。"
        lines.append(f"[{index}] {item.title}\n链接：{item.url}\n摘要：{clean_text(summary, summary_limit)}")
    return "\n\n".join(lines)


def normalize_topic_candidate(text):
    candidate = clean_text(text).replace("*", "")
    title_match = re.search(r"题目\s*[:：]\s*(.+)", candidate)
    if title_match:
        candidate = title_match.group(1)

    marker_pattern = r"(?:[；;|]\s*)?(?:" + "|".join(TOPIC_FIELD_LABELS) + r")\s*[:：]"
    candidate = re.split(marker_pattern, candidate, maxsplit=1)[0]
    candidate = re.sub(r"^[#\-\s\d.、（）()]+", "", candidate)
    candidate = re.sub(r"^选题[一二三四五六七八九十\d]*[:：]\s*", "", candidate)
    candidate = re.sub(r"^题目\s*[:：]\s*", "", candidate)
    candidate = candidate.strip("*：: 　|")

    quote_pairs = [("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'")]
    for left, right in quote_pairs:
        if candidate.startswith(left) and candidate.endswith(right):
            candidate = candidate[1:-1].strip()
            break

    return clean_text(candidate, 80)


def looks_like_topic(candidate):
    candidate = clean_text(candidate)
    if len(candidate) < 4:
        return False
    marker_pattern = r"(?:" + "|".join(TOPIC_FIELD_LABELS) + r")\s*[:：]"
    if re.search(marker_pattern, candidate):
        return False
    if re.match(r"^(收集|使用|通过|结合|展示|制作|下载|整理|分析|说明|讨论|呈现)", candidate):
        return False
    return True


def is_table_separator(text):
    text = text.replace("|", "").strip()
    return bool(text) and all(char in "-: " for char in text)


def extract_candidate_topics(topic_answer):
    table_topics = []
    for line in topic_answer.splitlines():
        line = clean_text(line)
        if not line.startswith("|") or is_table_separator(line):
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells:
            continue

        first_cell = clean_text(cells[0])
        if not first_cell or first_cell in {"题目", "选题"}:
            continue

        candidate = normalize_topic_candidate(first_cell)
        if looks_like_topic(candidate):
            table_topics.append(candidate)

    if table_topics:
        return table_topics

    topics = []
    for line in topic_answer.splitlines():
        line = clean_text(line)
        if not line or line.startswith("|"):
            continue

        normalized_line = line.replace("*", "")
        candidate = normalize_topic_candidate(normalized_line)

        if "题目" in normalized_line and looks_like_topic(candidate):
            topics.append(candidate)

    if topics:
        return topics

    skip_prefixes = ("以下", "当然", "根据", "好的", "可以", "我建议", "候选选题")
    for line in topic_answer.splitlines():
        line = clean_text(line)
        if not line or line.startswith(skip_prefixes):
            continue

        candidate = normalize_topic_candidate(line)

        if looks_like_topic(candidate):
            topics.append(candidate)
            break

    return topics


def extract_default_topic(topic_answer):
    topics = extract_candidate_topics(topic_answer)
    if topics:
        return topics[0]

    return clean_text(topic_answer, 80)


# 需求分析
def requirement_agent(user_input):
    return call_llm(
        limit_for_prompt(user_input, 1200),
        system_prompt="你是一个需求分析Agent，擅长提取任务要求、约束条件和隐含需求。必须准确保留用户原文中的数字、时间和人数，不要擅自改写。请用300字以内输出要点。",
        temperature=0.4,
        max_tokens=500,
    )


# 选题
def topic_agent(requirement_result):
    return call_llm(
        limit_for_prompt(requirement_result, 900),
        system_prompt="你是一个选题Agent，擅长提出适合课堂展示的项目选题。请给出3个候选选题，不要用表格。格式必须为：1. 题目：...；亮点：...；可实现性：...；展示风险：...。总字数控制在650字以内。",
        temperature=0.7,
        max_tokens=700,
    )


# 可行性评估
def critique_agent(project_design):
    return call_llm(
        limit_for_prompt(project_design, 1800),
        system_prompt="你是一个评判评估Agent，负责发现项目中的漏洞和不足。请重点指出选题是否太空泛、资料是否容易获得、课堂展示是否有技术含量。总字数控制在600字以内，并必须写完整，不要留下未完成的句子。",
        temperature=0.3,
        max_tokens=900,
    )


# 方案设计
def plan_agent(question, final_topic, requirement_result, topic_result, critique_result, research_materials):
    prompt = f"""
课堂项目要求：
{limit_for_prompt(question, 600)}

最终选题：
{limit_for_prompt(final_topic, 120)}

需求分析：
{limit_for_prompt(requirement_result, 500)}

选题结果：
{limit_for_prompt(topic_result, 600)}

可行性批判：
{limit_for_prompt(critique_result, 450)}

已检索到的资料：
{research_materials}

请基于以上信息输出一个可课堂展示的项目方案，控制在1800字以内。必须严格围绕“最终选题”，不得改用“选题结果”里的其他候选题；如果其他信息和最终选题冲突，以最终选题为准。必须写完整，如果篇幅不够，优先压缩表格和细节，不要留下空标题或未完成句子。要求：
1. 明确最终选题和研究背景。
2. 说明系统要解决的问题，以及为什么有现实意义。
3. 给出技术路线，体现不只是“让大模型扮演角色”。
4. 列出可用资料来源，并在相关论述后用[1][2]这样的编号引用上面的资料。
5. 给出功能模块、实现步骤、10分钟展示流程、两人分工、风险和备选方案。
"""
    return call_llm(prompt, system_prompt="你是一个方案设计Agent，负责给出严谨靠谱的方案。", temperature=0.4, max_tokens=2800)


def choose_final_topic(topic_answer):
    topics = extract_candidate_topics(topic_answer)
    print("\n请从上面的候选选题中输入最终选题。")
    if topics:
        print("已识别候选题：")
        for index, topic in enumerate(topics, 1):
            print(f"{index}. {topic}")
        print("也可以直接输入候选编号，例如 1、2、3。")

    default_topic = topics[0] if topics else extract_default_topic(topic_answer)
    final_topic = input(f"如果直接回车，将使用：{default_topic}\n最终选题：").strip()
    if final_topic.isdigit() and topics:
        index = int(final_topic) - 1
        if 0 <= index < len(topics):
            return topics[index]
        print("编号超出候选范围，将使用默认选题。")
        return default_topic

    if final_topic:
        return final_topic
    return default_topic


def main():
    question = input("\n请输入课堂项目要求：")

    requirement_answer = requirement_agent(question)
    print("\n需求分析：")
    print(requirement_answer)

    topic_answer = topic_agent(requirement_answer)
    print("\n选题分析：")
    print(topic_answer)

    final_topic = choose_final_topic(topic_answer)
    print(f"\n最终检索主题：{final_topic}")

    query_plan = search_query_agent(final_topic, topic_answer, requirement_answer)
    print("\n模型生成的技术要点：")
    print("、".join(query_plan["technical_points"]))
    print("\n模型生成的检索词：")
    for query in query_plan["search_queries"]:
        print(f"- {query}")

    research_results = research_topic(final_topic, search_queries=query_plan["search_queries"])
    research_materials = format_research_materials(research_results)
    prompt_research_materials = format_research_materials(
        research_results,
        summary_limit=PROMPT_SUMMARY_CHARS,
        max_items=PROMPT_RESEARCH_ITEMS,
    )
    print("\n检索资料：")
    print(research_materials)

    critique_answer = critique_agent(f"最终选题：{final_topic}\n\n候选选题：{topic_answer}\n\n检索资料：\n{prompt_research_materials}")
    print("\n选题批判：")
    print(critique_answer)

    plan_answer = plan_agent(question, final_topic, requirement_answer, topic_answer, critique_answer, prompt_research_materials)
    print("\n最终方案：")
    print(plan_answer)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"\n程序已停止：{exc}")
        sys.exit(1)
    except requests.exceptions.HTTPError as exc:
        print(f"\n程序已停止：模型服务拒绝了请求。{exc}")
        sys.exit(1)
