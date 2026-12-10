"""Short-lived, local foreground page context for live task relevance."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import math
import re
from threading import Lock, Timer
import time

from .focus_decision import UNKNOWN, UNRELATED, WORK, _PHONE_LEISURE, _domain, _normal
from .focus_evidence import Evidence
from .sensing_alignment import _time


@dataclass(frozen=True, repr=False)
class Page:
    text: str = ''
    route: str | None = None
    visible: str = ''

    def identity(self):
        return sha256((self.route + '\0' + _normal(self.text[:300])).encode()).hexdigest() if self.route else ''


@dataclass(frozen=True, repr=False)
class Topic:
    source: str
    name: str
    title: str = ''
    page: Page = Page()

    @property
    def purpose_only(self):
        """No specific foreground document to justify a model's judgement."""
        if self.source not in ('pc', 'browser'):
            return False
        subject = _subject(self.title, _service(self))
        return not subject or subject == self.name or bool(_GENERIC_TITLE.fullmatch(subject))

    @classmethod
    def current(cls, item, pages=None):
        v = item.values
        if item.source == 'phone':
            return cls('phone', _normal(v.get('app')))
        if item.source == 'browser':
            return cls('browser', _domain(v.get('domain')), v.get('title') or '',
                       pages.snapshot(item) if pages else Page())
        return cls('pc', _normal(v.get('process')), v.get('title') or '')


class LivePageContent:
    """One foreground page, joined only to the saved events that observed it."""

    supports_page_context = True

    def __init__(self, *, ttl_seconds=15., clock=time.monotonic):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError('invalid_page_content_ttl')
        self._clock = clock
        self._ttl = ttl_seconds
        self._lock = Lock()
        self._events = deque(maxlen=16)
        self._latest = self._timer = self._page = None
        self._expires = 0.
        self._snapshot = Page()

    def _drop(self):
        self._page = None
        self._snapshot = Page()
        self._events.clear()
        self._expires = 0.

    @property
    def _text(self):
        return self._snapshot.text

    def clear(self, *, before=None):
        with self._lock:
            self._drop()
            if before is not None:
                # Ignore a capture already in flight when the user revoked access.
                self._latest = before

    def _schedule_expiry(self, delay):
        # Erase text even if the extension stops and no further queries arrive.
        self._timer = Timer(delay, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self):
        with self._lock:
            self._timer = None
            remaining = self._expires - self._clock()
            if remaining > 0:
                self._schedule_expiry(remaining)
            else:
                self._drop()

    def __call__(self, record, text, *, route=None, visible=''):
        try:
            at = _time(record.get('timestamp_utc'))
        except ValueError:
            self.clear()
            return
        process = _normal(record.get('app_process'))
        domain = _domain(record.get('domain'))
        title = record.get('activity_title')
        event = record.get('event_type')
        page = (process, domain, title, route)
        with self._lock:
            now = self._clock()
            previous = self._latest
            if previous and at < previous:
                return  # Late delivery cannot restore an abandoned page.
            self._latest = at
            if (at == previous or record.get('source') != 'browser'
                    or record.get('activity_surface') != 'main_tab'
                    or not domain or process in ('', 'unknown') or not isinstance(title, str)
                    or event not in ('activated', 'updated', 'manual', 'window_focused',
                                     'page_focused', 'page_interaction', 'heartbeat')):
                self._drop()
                return
            if event == 'heartbeat':
                # A heartbeat never donates text. It can renew the exact current page.
                if (previous is None or self._page != page or not title.strip() or now >= self._expires
                        or (at - previous).total_seconds() >= self._ttl):
                    self._drop()
                    if not route or not title.strip():
                        return
                    self._page, self._snapshot = page, Page(route=route)
            else:
                self._drop()
                if not isinstance(text, str) or (not text.strip() and not route):
                    return
                self._page = page
                self._snapshot = Page(text[:1100], route, visible[:300] if text.strip() and route else '')
            self._events.append((at, event))
            self._expires = now + self._ttl
            if self._timer is None:
                self._schedule_expiry(self._ttl)

    def text(self, item: Evidence) -> str:
        return self.snapshot(item).text

    def snapshot(self, item: Evidence) -> Page:
        values = item.values
        if (item.source != 'browser' or values.get('status') != 'ok'
                or values.get('surface') != 'main_tab'):
            return Page()
        page = (_normal(values.get('process')), _domain(values.get('domain')), values.get('title'))
        with self._lock:
            if self._clock() >= self._expires:
                self._drop()
            if self._page and self._page[:3] == page and (item.observed_at, values.get('event')) in self._events:
                return self._snapshot
        return Page()


# Cross-language links between a goal and useful subject-specific material.
# A generic video, tutorial, editor, or web search does not establish a topic.
_SUBJECTS = (
    (r'机器人|focusbuddy|\bloopy\b|\brobot(?:s|ics)?\b',
     r'机器人|focusbuddy|\bloopy\b|\brobot(?:s|ics)?\b|单片机|嵌入式|舵机|传感器融合|语音唤醒|'
     r'\b(?:esp32\w*|arduino|microcontrollers?|servos?|raspberry pi|sensor fusion|wake word|embedded systems)\b'),
    (r'微积分|\bcalculus\b', r'微积分|定积分|求导|\b(?:calculus|derivatives?|integrals?)\b'),
    (r'线性代数|\blinear algebra\b', r'线性代数|矩阵运算|特征向量|\b(?:linear algebra|matrices|eigenvectors?)\b'),
    (r'编程|写代码|\b(?:coding|programming)\b', r'编程|代码调试|\b(?:programming|coding|debugging|source code)\b'),
)
_ENTERTAINMENT = re.compile(
    r'游戏(?:实况|直播|解说|攻略)|电竞(?:直播|比赛)|综艺|追剧|搞笑(?:视频|合集|集锦)|'
    r'电视剧|电影预告|娱乐八卦|直播带货|(?:篮球|足球|体育|球赛|赛事)(?:赛|比赛)?(?:直播|集锦|回放)|'
    r'第\s*[一二三四五六七八九十百\d]+\s*集|'
    r"\b(?:gameplay|gaming live|gam(?:e|ing) (?:live ?)?streams?|game walkthrough|let['’]?s play|"
    r'funny (?:cats?|dogs?|clips|videos|fails)|comedy clips|celebrity gossip|movie trailer|'
    r'episode \d+|sports highlights|live (?:football|basketball|sports)|music video|shopping haul)\b', re.ASCII)
_SHOPPING = re.compile(r'限时秒杀|限时抢购|全场包邮|领券下单|加入购物车|\b(?:flash sale|free shipping|add to cart)\b', re.ASCII)
_SHOPPING_GOAL = re.compile(
    r'购[物买]|采购|比价|选购|电商|营销|京东|淘宝|天猫|'
    r'\b(?:shopping|buy|order|sales|market(?:ing)?|retail|prices?|procurement|sourcing|'
    r'purchas(?:e|ing)|e-?commerce|joybuy|taobao|tmall|aliexpress|ebay)\b', re.ASCII)
_GAME_GOAL = re.compile(r'游戏|电竞|\b(?:steam(?:works)?|gaming|games?|gamedev|gameplay|esports)\b', re.ASCII)
# Match identities reported by each collector, never a brand substring in an
# arbitrary window title. Only dedicated storefronts belong here.
_GAME_STORES = {
    'pc': ('steam.exe', 'steamwebhelper.exe'),
    'browser': ('steampowered.com', 'steamcommunity.com'),
    'phone': ('steam', 'steam mobile'),
}
_RETAIL_STORES = {
    'pc': ('joybuy.exe',),
    'browser': ('joybuy.co.uk', 'joybuy.com', 'joybuy.de', 'joybuy.fr', 'joybuy.nl',
                'jd.com', 'taobao.com', 'tmall.com', 'aliexpress.com', 'ebay.co.uk', 'ebay.com'),
    'phone': ('joybuy', 'joybuy uk', '京东', '淘宝', '天猫', 'taobao', 'aliexpress', 'ebay'),
}
_GAMES = frozenset(('robloxplayerbeta.exe', 'league of legends.exe', 'valorant-win64-shipping.exe',
                    'genshinimpact.exe', 'yuanshen.exe', 'fortniteclient-win64-shipping.exe',
                    'cs2.exe', 'minecraft.windows.exe', 'dota2.exe'))
_MEDIA_GOAL = re.compile(
    r'电影|影视|游戏|电视剧|综艺|娱乐|剪辑|电竞|购物|社交媒体|体育|足球|篮球|'
    r'\b(?:film|movies?|gaming|games?|gameplay|entertainment|shopping|sports?|football|basketball|video editing|social media)\b', re.ASCII)
# Dedicated streaming sites have a reliable purpose even when a free-form
# spoken goal did not select a known task template. Do not include general
# search, tutorial, or user-content sites here.
IYIFAN_DOMAINS = ("iyf.tv", "kubb.tv")
STREAMING_DOMAINS = ("netflix.com", "disneyplus.com", *IYIFAN_DOMAINS)
_STREAMING_GOAL = re.compile(
    r'影视|电影|纪录片|剧集|电视剧|综艺|视频|拍摄|剪辑|爱壹帆|一帆|iyifan|iyf\.tv|kubb\.tv|奈飞|网飞|迪士尼|'
    r'\b(?:netflix|disney(?:plus)?|film|movies?|cinema|documentar(?:y|ies)|streaming|videos?|tv series)\b', re.ASCII)


def streaming_goal(goal):
    return bool(_STREAMING_GOAL.search(_normal(goal)))


def _matches_host(domain, hosts):
    return any(domain == host or domain.endswith("." + host) for host in hosts)


def _store(topic, stores):
    names = stores[topic.source]
    return _matches_host(topic.name, names) if topic.source == 'browser' else topic.name in names


_COMMON = frozenset("""
    about after assignment before build building code complete completing course coursework create creating
    design designing develop developing document draft drafting edit editing essay exam finish finishing
    focus from have help learn learning make making mode need notes paper practice prepare preparing
    presentation project read reading report research researching review reviewing revision school slides
    some study studying task test testing that this today tutorial using video want will with work working
    write writing your
""".split())
_GENERIC_TITLE = re.compile(
    r'^(?:new tab|home(?:page)?|untitled|loading|document\d*|search(?: results)?|visual studio code|'
    r'新标签页|主页|首页|未命名|新建文档|加载中|搜索结果)(?:\s*[-–|.].*)?$')
_TRANSIENT = re.compile(r'^(?:new tab|untitled|loading|about:blank|新标签页|未命名|加载中)[. …]*$')
_FEED = re.compile(
    r'^(?:for you|trending|shorts|reels|watch now|recommended videos|popular videos|'
    r'推荐视频|热门视频|热门短视频|短视频|为你推荐|推荐动态|热门直播)$')
_SUGGESTIONS = re.compile(r'(?:\b(?:recommended (?:for you|next)|suggested videos|up next|you might also like)\b|'
                          r'相关推荐|推荐视频|为你推荐|猜你喜欢|接下来播放)', re.ASCII)
_BADGE = re.compile(r'^\(\d{1,5}\)\s*')


def _service(topic):
    """Use the foreground service, not arbitrary words in a URL, subdomain or document."""
    if topic.source == 'pc':
        return topic.name.removesuffix('.exe')
    labels = topic.name.split('.')
    if len(labels) < 2:
        return ''
    if len(labels) >= 3 and labels[-2] in ('co', 'com', 'org', 'net') and len(labels[-1]) == 2:
        return labels[-3]
    return labels[-2]


def _subject(title, service):
    """Separate a document title from notification counts and the app's branding."""
    title = _BADGE.sub('', _normal(title))
    parts = re.split(r'\s+[-–—|]\s+', title)
    if len(parts) > 1 and parts[-1] == service:
        parts.pop()
    if parts and parts[0] == service:
        parts.pop(0)
    return ' - '.join(parts)


def _terms(value):
    english = {term for term in re.findall(r'[a-z][a-z0-9]{3,}', value) if term not in _COMMON}
    chinese = re.split(r'我要|我想|我的|今天|任务|准备|完成|学习|复习|开发|制作|设计|撰写|一[个台款篇份]|'
                       r'研究|关于|项目|课程|作业|报告|论文|视频|的|写|做|[^\u3400-\u9fff]', value)
    return english, {term for term in chinese if len(term) >= 2}


class TaskRelevance:
    """Refine broad process/domain rules with local topic evidence from a matched foreground."""

    def __init__(self, goal: str, pages: LivePageContent | None, review=None, *, topic_review=None):
        self.goal = goal
        self.pages = pages
        self.review = review
        self.topic_review = topic_review
        task = _normal(goal)
        self._words, self._phrases = _terms(task)
        self._subjects = [re.compile(page, re.ASCII) for target, page in _SUBJECTS
                          if re.search(target, task, re.ASCII)]
        self._media_task = bool(_MEDIA_GOAL.search(task))
        self._streaming_task = streaming_goal(task)
        self._shopping_task = bool(_SHOPPING_GOAL.search(task))
        self._game_task = bool(_GAME_GOAL.search(task))

    def _unrelated_store(self, topic):
        return ((not self._game_task and _store(topic, _GAME_STORES))
                or (not self._shopping_task and _store(topic, _RETAIL_STORES)))

    def _topic(self, value):
        words = set(re.findall(r'[a-z][a-z0-9]+', value))
        return (bool(words & self._words) or any(term in value for term in self._phrases)
                or any(pattern.search(value) for pattern in self._subjects))

    def phone_category(self, app):
        if not app or len(app) > 100:
            return UNKNOWN
        topic = Topic('phone', _normal(app))
        if _normal(self.goal) and self._unrelated_store(topic):
            return UNRELATED
        if self.topic_review:
            return self.topic_review(self.goal, topic)
        return self.review(self.goal, 'phone', app, '') if self.review else UNKNOWN

    def __call__(self, item: Evidence, baseline: str) -> str:
        values = item.values
        if item.source not in ('pc', 'browser') or not _normal(self.goal):
            return baseline
        if values.get('status') != 'ok':
            return UNKNOWN
        if item.source == 'browser':
            domain = _domain(values.get('domain'))
            if values.get('surface') not in ('main_tab', 'sidebar') or not domain:
                return UNKNOWN
            if (values.get('surface') == 'main_tab' and _matches_host(domain, STREAMING_DOMAINS)
                    and baseline != WORK and not self._streaming_task):
                # Explicit title matches were already handled by TaskProfile.
                # A recommendation or a delayed model guess must not clear the timer.
                return UNRELATED
            topic = Topic.current(item, self.pages)
            body = topic.page.text
        elif values.get('surface') == 'application':
            topic = Topic.current(item)
            if baseline != WORK and (
                    (topic.name in ('netflix.exe', 'disneyplus.exe') and not self._streaming_task)
                    or (topic.name in _GAMES and not self._media_task
                        and not self._topic(topic.name.removesuffix('.exe')))):
                return UNRELATED
            body = ''
        else:
            return UNKNOWN
        title = values.get('title') or ''
        service = _service(topic)
        page = _subject(title, service)
        if _TRANSIENT.fullmatch(page) and not body:
            return baseline
        if topic.purpose_only or page.endswith('(firefox sidebar)'):
            page = ''
        # Deciding whether to browse a feed is different from deciding whether
        # a specific tutorial helps the task. Reuse the cross-device category
        # only on a landing page, never on arbitrary content from that service.
        landing = not page and (bool(title.strip()) or item.source == 'pc')
        leisure = len(service) >= 3 and service in _PHONE_LEISURE
        if (baseline != WORK and values.get('surface') != 'sidebar'
                and ((leisure and landing) or _FEED.fullmatch(page))
                and not (self._media_task or self._streaming_task or self._topic(service))):
            return UNRELATED
        body = _SUGGESTIONS.split(_normal(body), maxsplit=1)[0]
        if (baseline != WORK and values.get('surface') != 'sidebar' and self._unrelated_store(topic)):
            # A task-related product or reference can be legitimate. Recommendations
            # elsewhere on a shop page must not override an unrelated product title.
            if self._topic(page.replace('_', ' ') or body):
                return WORK
            return UNRELATED
        # A specific title outranks incidental recommendations in the excerpt.
        for content in (page.replace('_', ' '), body):
            if not content:
                continue
            related = self._topic(content)
            diversion = not self._media_task and bool(_ENTERTAINMENT.search(content))
            if related and diversion:
                break
            if related:
                return WORK
            if diversion or (not self._shopping_task and _SHOPPING.search(content)):
                return UNRELATED
        if baseline == UNRELATED or (not self.review and not self.topic_review):
            return baseline
        # A tool or domain match alone cannot establish the topic of a document.
        # Keep the old tool default when the page supplies no meaningful context.
        useful = re.sub(r'[\W_]+', '', page + body)
        if self.topic_review:
            # A bare service name is still useful to a purpose classifier.
            # A neutral home/search page needs no verdict based on missing text.
            if not useful and (baseline == WORK or (item.source == 'browser' and not title.strip())):
                return baseline
            if not topic.name or topic.name == 'unknown' or values.get('surface') == 'sidebar':
                return baseline
            return self.topic_review(self.goal, topic)
        if baseline == WORK and not body:
            return baseline
        if len(useful) < 7 and len(re.findall(r'[\u3400-\u9fff]', useful)) < 4:
            return baseline
        try:
            answer = self.review(self.goal, item.source, title, topic.page.text)
        except Exception:
            return UNKNOWN
        return answer if answer in (WORK, UNRELATED) else UNKNOWN
