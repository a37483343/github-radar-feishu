#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GitHub 开源情报飞书推送机器人（早晚双报版）
功能：
1. 抓取今日 GitHub Trending 飙升榜（Top N）
2. 通过 GitHub Search API 挖掘近 7 天新发布的潜力黑马仓库（去重）
3. 使用 GitHub API 稳定获取真实 README，调用硅基流动 AI 做结构化中文深度分析
4. 主模型额度耗尽/异常时自动无缝切换至免费模型，也支持一键强制免费模型
5. 以双卡片（🔥 今日飙升榜 + 🆕 近7天新发布黑马榜）精美排版推送至飞书群
"""

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import requests
from bs4 import BeautifulSoup
from openai import OpenAI

# ==============================================================================
# 配置区域 - 通过环境变量读取
# ==============================================================================

BEIJING_TZ = timezone(timedelta(hours=8))

# 硅基流动 API 配置
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_MODEL = os.getenv("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V3").strip()
SILICONFLOW_TIMEOUT = int(os.getenv("SILICONFLOW_TIMEOUT", "60"))

# 一键切换免费模型开关（true 时跳过付费模型，直接使用免费模型）
USE_FREE_MODEL = os.getenv("USE_FREE_MODEL", "false").strip().lower() == "true"

# 免费模型兜底链（均为硅基流动实时可用免费对话模型）
_DEFAULT_FREE_MODELS = "Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen3-8B,THUDM/GLM-4-9B-0414"
SILICONFLOW_FREE_MODELS = [
    m.strip()
    for m in os.getenv("SILICONFLOW_FREE_MODELS", _DEFAULT_FREE_MODELS).split(",")
    if m.strip()
]

# 飞书机器人配置
FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL", "")
FEISHU_EXTRA_WEBHOOK_URLS = os.getenv("FEISHU_EXTRA_WEBHOOK_URLS", "")
FEISHU_MESSAGE_TYPE = "interactive"

# GitHub 数据源配置
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_TRENDING_URL = "https://github.com/trending"
GITHUB_SINCE = os.getenv("GITHUB_SINCE", "daily")
GITHUB_LANGUAGE = os.getenv("GITHUB_LANGUAGE", "").strip()
TRENDING_LIMIT = int(os.getenv("TRENDING_LIMIT", "6"))
NEW_REPOS_LIMIT = int(os.getenv("NEW_REPOS_LIMIT", "5"))
NEW_REPOS_DAYS = int(os.getenv("NEW_REPOS_DAYS", "7"))
NEW_REPOS_MIN_STARS = int(os.getenv("NEW_REPOS_MIN_STARS", "30"))

# 爬虫与并发配置
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
RETRY_DELAY = int(os.getenv("RETRY_DELAY", "5"))
AI_CONCURRENCY = int(os.getenv("AI_CONCURRENCY", "3"))

# 日志配置
LOG_ENABLED = os.getenv("LOG_ENABLED", "true").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


# ==============================================================================
# 工具函数
# ==============================================================================

def beijing_now():
    """获取当前北京时间"""
    return datetime.now(BEIJING_TZ)


def get_edition_meta(now=None):
    """根据北京时间返回早报/晚报元信息"""
    now = now or beijing_now()
    if now.hour < 15:
        return {
            "emoji": "🌅",
            "label": "早报",
            "trending_title": f"🌅 GitHub 开源早报 · 今日飙升榜 ({now.strftime('%m/%d')})",
            "new_title": f"🆕 GitHub 开源早报 · 近 {NEW_REPOS_DAYS} 天新发布黑马 ({now.strftime('%m/%d')})",
            "trending_color": "indigo",
            "new_color": "turquoise",
        }
    return {
        "emoji": "🌙",
        "label": "晚报",
        "trending_title": f"🌙 GitHub 开源晚报 · 今日飙升榜 ({now.strftime('%m/%d')})",
        "new_title": f"🆕 GitHub 开源晚报 · 近 {NEW_REPOS_DAYS} 天新发布黑马 ({now.strftime('%m/%d')})",
        "trending_color": "blue",
        "new_color": "purple",
    }


def log(message, level="INFO"):
    """输出日志"""
    if LOG_ENABLED:
        timestamp = beijing_now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}", flush=True)


def validate_env():
    """验证必要的环境变量是否配置"""
    errors = []

    if not SILICONFLOW_API_KEY:
        errors.append("未配置 SILICONFLOW_API_KEY 环境变量")

    if not FEISHU_WEBHOOK_URL.strip():
        errors.append("未配置 FEISHU_WEBHOOK_URL 环境变量")

    if errors:
        log("环境变量配置错误：", "ERROR")
        for error in errors:
            log(f"  - {error}", "ERROR")
        log("请检查 GitHub Secrets 配置", "ERROR")
        sys.exit(1)

    log("环境变量验证通过")


def format_number(num_str):
    """格式化数字（例如：1.2k -> 1200）"""
    if isinstance(num_str, (int, float)):
        return int(num_str)
    num_str = str(num_str).strip()
    if not num_str:
        return 0

    cleaned = num_str.replace(",", "").strip()
    multiplier = 1
    if cleaned.lower().endswith("k"):
        multiplier = 1000
        cleaned = cleaned[:-1]
    elif cleaned.lower().endswith("m"):
        multiplier = 1_000_000
        cleaned = cleaned[:-1]

    try:
        return int(float(cleaned) * multiplier)
    except ValueError:
        return 0


def format_stars(stars):
    """格式化星数显示"""
    if stars >= 10000:
        return f"{stars / 1000:.1f}k"
    if stars >= 1000:
        return f"{stars / 1000:.1f}k"
    return str(stars)


def get_language_emoji(language):
    """获取编程语言 emoji"""
    emoji_map = {
        "Python": "🐍",
        "JavaScript": "📜",
        "TypeScript": "📘",
        "Java": "☕",
        "Go": "🐹",
        "Rust": "🦀",
        "C++": "⚡",
        "C": "🔧",
        "C#": "🟣",
        "PHP": "🐘",
        "Ruby": "💎",
        "Swift": "🦉",
        "Kotlin": "🎯",
        "Dart": "🎯",
        "HTML": "🌐",
        "CSS": "🎨",
        "Vue": "💚",
        "Shell": "💻",
        "Jupyter Notebook": "📓",
        "Zig": "⚡",
        "Lua": "🌙",
    }
    return emoji_map.get(language or "", "💻")


def rank_badge(index):
    """返回排名徽章"""
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    return medals.get(index, f"**#{index}**")


def escape_md(text):
    """清理换行和多余空白，防止破坏飞书 Markdown 布局"""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text


def days_ago_label(created_at_iso):
    """将 ISO 时间转换为可读的发布时间标签"""
    if not created_at_iso:
        return ""
    try:
        dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00")).astimezone(BEIJING_TZ)
        delta_days = (beijing_now().date() - dt.date()).days
        if delta_days <= 0:
            return f"今天发布 ({dt.strftime('%m-%d')})"
        if delta_days == 1:
            return f"昨天发布 ({dt.strftime('%m-%d')})"
        return f"{delta_days} 天前发布 ({dt.strftime('%m-%d')})"
    except Exception:
        return created_at_iso[:10]


# ==============================================================================
# 爬虫模块 - GitHub Trending + 近7天新发布黑马 + 稳定 README 拉取
# ==============================================================================

class GitHubTrendingCrawler:
    """GitHub Trending & 新发布飙升仓库采集器"""

    def __init__(self):
        self.url = GITHUB_TRENDING_URL
        self.since = GITHUB_SINCE
        self.language = GITHUB_LANGUAGE
        self.timeout = REQUEST_TIMEOUT
        self.max_retries = MAX_RETRIES
        self.retry_delay = RETRY_DELAY
        self.github_token = GITHUB_TOKEN

        self.web_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/128.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }

        self.api_headers = {
            "User-Agent": "GitHubTrendingBot-Feishu",
            "Accept": "application/vnd.github+json",
        }
        if self.github_token:
            self.api_headers["Authorization"] = f"Bearer {self.github_token}"

    def fetch_readme(self, repo_name_or_url):
        """优先通过 GitHub REST API Raw 模式获取真实 README，失败则回退 raw.githubusercontent.com"""
        full_name = repo_name_or_url.replace("https://github.com/", "").strip("/")
        if "/" not in full_name:
            return ""

        # 1. 官方 GitHub API 直接返回 raw Markdown（携带 GITHUB_TOKEN 极稳，不会 503）
        api_url = f"https://api.github.com/repos/{full_name}/readme"
        raw_api_headers = dict(self.api_headers)
        raw_api_headers["Accept"] = "application/vnd.github.raw+json"
        try:
            resp = requests.get(api_url, headers=raw_api_headers, timeout=15)
            if resp.status_code == 200 and resp.text.strip():
                return self._clean_readme(resp.text)
        except Exception as e:
            log(f"API 获取 README 失败 {full_name}：{str(e)}", "DEBUG")

        # 2. 回退到 raw.githubusercontent.com
        for branch in ("main", "master"):
            raw_url = f"https://raw.githubusercontent.com/{full_name}/{branch}/README.md"
            try:
                resp = requests.get(raw_url, headers={"User-Agent": "GitHubTrendingBot-Feishu"}, timeout=12)
                if resp.status_code == 200 and resp.text.strip():
                    return self._clean_readme(resp.text)
            except Exception:
                continue

        return ""

    def _clean_readme(self, raw_text):
        """清理 README 中的 HTML 标签、图片徽章与多余空行，保留最有价值的前 3000 字符"""
        text = re.sub(r"<!--.*?-->", "", raw_text, flags=re.DOTALL)
        text = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", text)
        text = re.sub(r"<img[^>]*>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()[:3000]

    def fetch_repo_metadata(self, full_name):
        """通过 GitHub API 补充创建时间、Topics 等元信息"""
        try:
            resp = requests.get(
                f"https://api.github.com/repos/{full_name}",
                headers=self.api_headers,
                timeout=12,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "created_at": data.get("created_at", ""),
                    "topics": data.get("topics", [])[:5],
                    "license": (data.get("license") or {}).get("spdx_id", ""),
                    "homepage": data.get("homepage", "") or "",
                }
        except Exception as e:
            log(f"补充仓库元信息失败 {full_name}：{str(e)}", "DEBUG")
        return {}

    def fetch_trending(self):
        """爬取 GitHub Trending 数据"""
        log("开始爬取 GitHub Trending...")

        for attempt in range(self.max_retries):
            try:
                params = {"since": self.since}
                if self.language:
                    params["language"] = self.language

                log(f"网页爬取（尝试 {attempt + 1}/{self.max_retries}）...")
                response = requests.get(
                    self.url,
                    params=params,
                    headers=self.web_headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()

                repos = self._parse_html(response.text)
                log(f"成功爬取 {len(repos)} 个 Trending 仓库")
                return repos

            except Exception as e:
                log(f"爬取失败（尝试 {attempt + 1}/{self.max_retries}）：{str(e)}", "ERROR")
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)
                    log(f"等待 {wait_time} 秒后重试...", "INFO")
                    time.sleep(wait_time)

        log("所有爬取尝试均失败", "ERROR")
        return []

    def fetch_new_rising_repos(self, exclude_names=None, limit=None):
        """通过 GitHub Search API 抓取近 N 天刚创建、涨星最快的新项目黑马"""
        limit = limit or NEW_REPOS_LIMIT
        exclude_set = {n.lower() for n in (exclude_names or [])}
        since_date = (beijing_now() - timedelta(days=NEW_REPOS_DAYS)).strftime("%Y-%m-%d")

        query_parts = [
            f"created:>={since_date}",
            f"stars:>={NEW_REPOS_MIN_STARS}",
            "fork:false",
        ]
        if self.language:
            query_parts.append(f"language:{self.language}")
        query = " ".join(query_parts)

        log(f"开始挖掘近 {NEW_REPOS_DAYS} 天新发布飙升仓库（query: {query}）...")
        try:
            resp = requests.get(
                "https://api.github.com/search/repositories",
                params={"q": query, "sort": "stars", "order": "desc", "per_page": max(limit * 3, 20)},
                headers=self.api_headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])

            results = []
            for item in items:
                full_name = item.get("full_name", "")
                if not full_name or full_name.lower() in exclude_set:
                    continue
                if item.get("archived") or item.get("disabled"):
                    continue

                stars = int(item.get("stargazers_count", 0))
                forks = int(item.get("forks_count", 0))
                created_at = item.get("created_at", "")
                # 估算日均涨星
                avg_daily = stars
                try:
                    dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    age_days = max(1, (datetime.now(timezone.utc) - dt).days or 1)
                    avg_daily = max(1, round(stars / age_days))
                except Exception:
                    pass

                results.append({
                    "name": full_name,
                    "author": (item.get("owner") or {}).get("login", ""),
                    "project_name": item.get("name", ""),
                    "url": item.get("html_url", f"https://github.com/{full_name}"),
                    "description": item.get("description") or "",
                    "language": item.get("language") or "Other",
                    "stars": stars,
                    "forks": forks,
                    "today_stars": avg_daily,
                    "formatted_stars": format_stars(stars),
                    "formatted_forks": format_stars(forks),
                    "formatted_today_stars": format_stars(avg_daily),
                    "created_at": created_at,
                    "created_label": days_ago_label(created_at),
                    "topics": (item.get("topics") or [])[:5],
                    "is_new_release": True,
                })
                if len(results) >= limit:
                    break

            log(f"成功挖掘 {len(results)} 个近 {NEW_REPOS_DAYS} 天新发布黑马仓库")
            return results

        except Exception as e:
            log(f"挖掘新发布仓库失败（将仅推送 Trending 榜）：{str(e)}", "WARNING")
            return []

    def _parse_html(self, html):
        """解析 HTML 提取仓库信息"""
        soup = BeautifulSoup(html, "lxml")
        repos = []

        for article in soup.find_all("article", class_="Box-row"):
            try:
                repo = self._extract_repo_info(article)
                if repo:
                    repos.append(repo)
            except Exception as e:
                log(f"解析仓库信息失败：{str(e)}", "WARNING")
        return repos

    def _extract_repo_info(self, article):
        """提取单个仓库的信息"""
        title_element = article.find("h2", class_="h3")
        if not title_element:
            return None
        link_element = title_element.find("a")
        if not link_element:
            return None

        repo_name = link_element.get_text().strip().replace("\n", "").replace(" ", "")
        repo_url = "https://github.com" + link_element.get("href", "")
        parts = repo_name.split("/")
        author = parts[0] if len(parts) >= 2 else ""
        project_name = parts[1] if len(parts) >= 2 else repo_name

        desc_element = article.find("p", class_="col-9")
        description = desc_element.get_text().strip() if desc_element else ""

        language_element = article.find("span", itemprop="programmingLanguage")
        language = language_element.get_text().strip() if language_element else "Other"

        stars_element = article.find("a", href=lambda x: x and "/stargazers" in x)
        stars = format_number(stars_element.get_text()) if stars_element else 0

        forks_element = article.find("a", href=lambda x: x and "/forks" in x)
        forks = format_number(forks_element.get_text()) if forks_element else 0

        today_stars_element = article.find("span", class_="d-inline-block float-sm-right")
        today_stars = 0
        if today_stars_element:
            txt = today_stars_element.get_text().strip()
            m = re.search(r"([\d,]+)\s+stars", txt)
            if m:
                today_stars = format_number(m.group(1))

        return {
            "name": repo_name,
            "author": author,
            "project_name": project_name,
            "url": repo_url,
            "description": description,
            "language": language,
            "stars": stars,
            "forks": forks,
            "today_stars": today_stars,
            "formatted_stars": format_stars(stars),
            "formatted_forks": format_stars(forks),
            "formatted_today_stars": format_stars(today_stars),
            "created_at": "",
            "created_label": "",
            "topics": [],
            "is_new_release": False,
        }


# ==============================================================================
# AI 分析模块 - 硅基流动 API（支持额度不足自动无缝切换免费模型）
# ==============================================================================

class SiliconFlowSummarizer:
    """硅基流动 AI 分析器（支持主模型 -> 免费模型自动降级）"""

    QUOTA_KEYWORDS = (
        "balance",
        "insufficient",
        "quota",
        "credit",
        "payment",
        "recharge",
        "402",
        "403",
        "429",
        "rate limit",
        "not enough",
        "余额",
        "额度",
    )

    def __init__(self):
        self.api_key = SILICONFLOW_API_KEY
        self.base_url = SILICONFLOW_BASE_URL
        self.timeout = SILICONFLOW_TIMEOUT

        # 构建模型优先级队列
        if USE_FREE_MODEL:
            candidates = list(SILICONFLOW_FREE_MODELS)
        else:
            candidates = [SILICONFLOW_MODEL] + list(SILICONFLOW_FREE_MODELS)

        self.model_chain = list(dict.fromkeys(m for m in candidates if m))
        self.active_model_index = 0
        self.fallback_triggered = False
        self.fallback_reason = ""

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    @property
    def active_model(self):
        return self.model_chain[self.active_model_index]

    def _is_quota_or_model_error(self, exc):
        """判断是否属于余额不足/限流/模型不可用错误，需要自动切免费模型"""
        status = getattr(exc, "status_code", None)
        if status in (400, 402, 403, 404, 429):
            return True
        msg = str(exc).lower()
        return any(kw in msg for kw in self.QUOTA_KEYWORDS)

    def _chat(self, system_prompt, user_prompt, max_tokens=700, temperature=0.5):
        """带自动免费模型降级的对话调用"""
        last_error = None
        while self.active_model_index < len(self.model_chain):
            model = self.active_model
            try:
                kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                # Qwen3 系列关闭冗长思维链，加速响应并避免 JSON 被截断
                if "Qwen3" in model or "qwen3" in model:
                    kwargs["extra_body"] = {"enable_thinking": False}

                resp = self.client.chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                # 兜底剥离可能残留的 <think>...</think>
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                return text

            except Exception as exc:
                last_error = exc
                log(f"模型 {model} 调用失败：{str(exc)}", "WARNING")
                if self._is_quota_or_model_error(exc) and self.active_model_index + 1 < len(self.model_chain):
                    prev_model = model
                    self.active_model_index += 1
                    self.fallback_triggered = True
                    self.fallback_reason = f"{prev_model} 不可用/额度不足"
                    log(f"⚡ 自动切换至免费备用模型：{self.active_model}", "WARNING")
                    continue
                raise

        raise last_error or RuntimeError("所有模型均调用失败")

    def analyze_project(self, repo, readme_content=""):
        """对单个项目进行结构化深度分析"""
        log(f"正在分析项目 [{self.active_model}]: {repo['name']}")
        prompt = self._build_prompt(repo, readme_content)

        try:
            raw = self._chat(
                system_prompt=(
                    "你是资深开源技术主编，擅长阅读 GitHub 仓库信息和 README，"
                    "用精炼、有信息量、不空洞的中文输出结构化点评。"
                ),
                user_prompt=prompt,
                max_tokens=700,
                temperature=0.4,
            )
            parsed = self._parse_result(raw, repo)
            log(f"项目 {repo['name']} 分析完成")
            return parsed
        except Exception as e:
            log(f"项目分析失败 {repo['name']}：{str(e)}", "ERROR")
            return self._default_analysis(repo)

    def summarize_overview(self, trending_repos, new_repos):
        """生成顶部「今日开源风向」一句话总览和 3 个热词标签"""
        brief_lines = []
        for r in trending_repos[:8]:
            ai = r.get("ai_analysis", {})
            brief_lines.append(f"- [热榜] {r['name']} ({r['language']}, +{r['formatted_today_stars']}): {ai.get('one_liner') or r['description'][:80]}")
        for r in new_repos[:6]:
            ai = r.get("ai_analysis", {})
            brief_lines.append(f"- [新星] {r['name']} ({r['language']}, ⭐{r['formatted_stars']}): {ai.get('one_liner') or r['description'][:80]}")

        prompt = (
            "下面是本期 GitHub 飙升榜与近7天新发布黑马项目列表：\n"
            + "\n".join(brief_lines)
            + '\n\n请用 JSON 返回：\n'
            '{\n'
            '  "hot_keywords": "3个简短技术热词，用 · 连接，总长不超过16字，例如：AI Agent · 安全红队 · 端侧模型",\n'
            '  "trend_summary": "1~2句精炼总结今天开源圈最值得关注的技术动向，不超过75字，不要废话"\n'
            '}\n只返回 JSON。'
        )
        try:
            raw = self._chat(
                system_prompt="你是资深开源技术主编，擅长提炼当日 GitHub 生态风向。",
                user_prompt=prompt,
                max_tokens=300,
                temperature=0.4,
            )
            data = self._extract_json(raw)
            if data and data.get("trend_summary"):
                return {
                    "hot_keywords": escape_md(data.get("hot_keywords", "开源热点 · AI 工具")),
                    "trend_summary": escape_md(data.get("trend_summary", "")),
                }
        except Exception as e:
            log(f"生成趋势总览失败：{str(e)}", "WARNING")

        # 降级统计主要语言
        langs = []
        for r in trending_repos + new_repos:
            lang = r.get("language")
            if lang and lang != "Other" and lang not in langs:
                langs.append(lang)
        return {
            "hot_keywords": " · ".join(langs[:3]) if langs else "开源趋势",
            "trend_summary": f"本期共收录 {len(trending_repos)} 个今日飙升项目与 {len(new_repos)} 个近 {NEW_REPOS_DAYS} 天新发布潜力黑马，涵盖 {', '.join(langs[:4]) or '多个技术方向'}。",
        }

    def analyze_repos(self, repos, limit=10, crawler=None):
        """批量并发分析项目（先稳定拉取 README 与元信息，再做 AI 提炼）"""
        repos_to_analyze = repos[:limit]
        log(f"开始批量分析 {len(repos_to_analyze)} 个项目（并发数={AI_CONCURRENCY}）...")

        def _process_one(repo):
            readme_content = ""
            if crawler:
                readme_content = crawler.fetch_readme(repo["name"])
                if not repo.get("created_at"):
                    meta = crawler.fetch_repo_metadata(repo["name"])
                    if meta.get("created_at"):
                        repo["created_at"] = meta["created_at"]
                        repo["created_label"] = days_ago_label(meta["created_at"])
                    if meta.get("topics"):
                        repo["topics"] = meta["topics"]
            repo["ai_analysis"] = self.analyze_project(repo, readme_content)
            return repo

        # 先串行分析第 1 个项目，若主模型余额不足可第一时间触发降级，避免并发重复撞墙
        if repos_to_analyze:
            _process_one(repos_to_analyze[0])

        if len(repos_to_analyze) > 1:
            workers = max(1, min(AI_CONCURRENCY, len(repos_to_analyze) - 1))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_process_one, r) for r in repos_to_analyze[1:]]
                for fut in as_completed(futures):
                    fut.result()

        log(f"批量分析完成，共分析 {len(repos_to_analyze)} 个项目（当前模型：{self.active_model}）")
        return repos_to_analyze

    def _build_prompt(self, repo, readme_content):
        topics_str = ", ".join(repo.get("topics") or []) or "无"
        extra_tag = f"发布时间: {repo['created_label']}\n" if repo.get("created_label") else ""
        prompt = (
            f"请深入分析以下 GitHub 开源项目：\n"
            f"项目名称: {repo['name']}\n"
            f"编程语言: {repo['language']}\n"
            f"Star 数: {repo['stars']}（近期增量/日均: +{repo['today_stars']}）\n"
            f"{extra_tag}"
            f"Topics 标签: {topics_str}\n"
            f"官方简介: {repo['description'] or '无'}\n\n"
        )
        if readme_content:
            prompt += f"README 核心内容：\n{readme_content[:2400]}\n\n"

        prompt += """请按以下 JSON 格式返回，务必说人话、信息密度高、禁止套话：
{
  "category": "2~5字的精炼领域标签，如 AI代理、开发工具、安全红队、模型训练、性能优化",
  "one_liner": "一句话看懂它是干什么的（18~42字，直接陈述核心功能，不要以‘该项目是’开头）",
  "highlights": [
    "具体功能或技术实现亮点（18~38字，禁止加‘亮点1：’等前缀）",
    "与同类相比的优势、实测数据或关键特性（18~38字，禁止加‘亮点2：’等前缀）"
  ],
  "audience": "适合谁用（10~22字，简短精炼）"
}
只返回合法 JSON，不要输出 Markdown 代码块或任何额外文字。"""
        return prompt

    def _clean_highlight(self, text):
        text = escape_md(text)
        text = re.sub(r"^(?:核心)?(?:亮点|卖点|特色|优势)\s*\d*\s*[：:、.．\-]\s*", "", text)
        return text.strip()

    def _extract_json(self, text):
        start_idx = text.find("{")
        if start_idx == -1:
            return None
        depth = 0
        end_idx = -1
        for i in range(start_idx, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        if end_idx > start_idx:
            try:
                return json.loads(text[start_idx:end_idx])
            except Exception:
                return None
        return None

    def _parse_result(self, result_text, repo):
        parsed = self._extract_json(result_text)
        if isinstance(parsed, dict):
            one_liner = escape_md(parsed.get("one_liner") or parsed.get("chinese_description") or "")
            raw_highlights = parsed.get("highlights")
            highlights = []
            if isinstance(raw_highlights, list):
                highlights = [self._clean_highlight(h) for h in raw_highlights if self._clean_highlight(h)][:2]
            elif isinstance(parsed.get("highlight"), str) and parsed["highlight"].strip():
                highlights = [self._clean_highlight(parsed["highlight"])]

            category = escape_md(parsed.get("category") or repo.get("language") or "开源")[:8]
            audience = escape_md(parsed.get("audience") or "")
            if one_liner:
                return {
                    "category": category,
                    "one_liner": one_liner,
                    "highlights": highlights,
                    "audience": audience,
                    "chinese_description": one_liner,
                    "highlight": highlights[0] if highlights else "",
                }

        return self._default_analysis(repo, fallback_text=escape_md(result_text)[:100])

    def _default_analysis(self, repo, fallback_text=""):
        desc = fallback_text or escape_md(repo.get("description", "")) or "暂无项目简介，点击标题查看详情"
        return {
            "category": repo.get("language") or "开源项目",
            "one_liner": desc[:90],
            "highlights": [],
            "audience": "",
            "chinese_description": desc[:90],
            "highlight": "",
        }


# ==============================================================================
# 美化模块 - 飞书 Card JSON 2.0 极简杂志风双卡片构建器
# ==============================================================================

class AgentSkillsBeautifier:
    """飞书 Card JSON 2.0 交互卡片构建器（清晰层级、克制配色、可折叠详情）"""

    TAG_COLORS = ("blue", "turquoise", "indigo", "purple", "orange", "green")

    def build_cards(self, trending_repos, new_repos=None, overview=None, model_info=None):
        """构建双卡片：[今日飙升榜, 近7天新发布黑马榜]"""
        now = beijing_now()
        meta = get_edition_meta(now)
        new_repos = new_repos or []
        overview = overview or {}
        model_info = model_info or {}

        cards = []
        if trending_repos:
            cards.append(self._build_trending_card(trending_repos, new_repos, overview, meta, now, model_info))
        if new_repos:
            cards.append(self._build_new_repos_card(new_repos, meta, now, model_info))
        return cards

    def beautify(self, repos):
        """兼容旧调用接口：返回精简 Markdown 文本"""
        date = beijing_now().strftime("%Y-%m-%d")
        lines = [f"# GitHub 热榜日报 - {date}", ""]
        for i, repo in enumerate(repos, 1):
            ai = repo.get("ai_analysis", {})
            desc = ai.get("one_liner") or ai.get("chinese_description") or repo.get("description", "")
            lines.append(f"{i}. **[{repo['name']}]({repo['url']})** · {repo['formatted_stars']} ★ (+{repo['formatted_today_stars']})")
            if desc:
                lines.append(desc)
            lines.append("")
        return "\n".join(lines)

    def _tag_color(self, category):
        """按类别稳定映射柔和胶囊色"""
        idx = sum(ord(ch) for ch in (category or "")) % len(self.TAG_COLORS)
        return self.TAG_COLORS[idx]

    def _build_trending_card(self, trending_repos, new_repos, overview, meta, now, model_info):
        """卡片 1：GitHub 今日飙升榜（Card JSON 2.0）"""
        top_gainer = max(trending_repos, key=lambda r: r.get("today_stars", 0))
        top_gainer_short = top_gainer["name"].split("/")[-1][:16]

        elements = [
            # 顶部 3 列精简指标卡（浅灰底、主次分明、无杂乱 emoji）
            {
                "tag": "column_set",
                "flex_mode": "bisect",
                "background_style": "grey",
                "horizontal_spacing": "12px",
                "columns": [
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 1,
                        "vertical_align": "center",
                        "elements": [{
                            "tag": "markdown",
                            "content": f"<font color='grey'>本期精选</font>\n**{len(trending_repos)}** 热榜 · **{len(new_repos)}** 新星",
                        }],
                    },
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 1,
                        "vertical_align": "center",
                        "elements": [{
                            "tag": "markdown",
                            "content": f"<font color='grey'>今日涨星王</font>\n<font color='orange'>**+{top_gainer['formatted_today_stars']}**</font>  <font color='grey'>{top_gainer_short}</font>",
                        }],
                    },
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 1,
                        "vertical_align": "center",
                        "elements": [{
                            "tag": "markdown",
                            "content": f"<font color='grey'>今日热词</font>\n**{overview.get('hot_keywords', '开源趋势')}**",
                        }],
                    },
                ],
            },
        ]

        if overview.get("trend_summary"):
            elements.append({
                "tag": "markdown",
                "content": f"> <font color='grey'>本期风向｜</font>{overview['trend_summary']}",
            })

        elements.append({"tag": "hr"})

        # 逐条项目区块
        for idx, repo in enumerate(trending_repos, 1):
            elements.extend(self._build_repo_elements(repo, idx, is_new_section=False))
            if idx < len(trending_repos):
                elements.append({"tag": "hr"})

        # 底部双按钮并排
        elements.append(self._build_button_row([
            ("查看 GitHub Trending 原榜", "https://github.com/trending", "primary"),
            ("打开 Trendshift 实时榜", "https://trendshift.io", "default"),
        ]))

        elements.append(self._build_footer_markdown(now, model_info))

        return {
            "msg_type": "interactive",
            "card": {
                "schema": "2.0",
                "config": {"wide_screen_mode": True, "enable_forward": True},
                "header": {
                    "title": {"tag": "plain_text", "content": f"GitHub 开源{meta['label']} · 今日飙升榜"},
                    "subtitle": {"tag": "plain_text", "content": f"{now.strftime('%Y-%m-%d %H:%M')} · 每天早晚自动推送"},
                    "template": meta["trending_color"],
                    "text_tag_list": [{
                        "tag": "text_tag",
                        "text": {"tag": "plain_text", "content": f"Top {len(trending_repos)}"},
                        "color": "blue",
                    }],
                },
                "body": {
                    "padding": "14px 16px 14px 16px",
                    "vertical_spacing": "10px",
                    "elements": elements,
                },
            },
        }

    def _build_new_repos_card(self, new_repos, meta, now, model_info):
        """卡片 2：近 7 天新发布潜力黑马榜（Card JSON 2.0）"""
        since_date = (now - timedelta(days=NEW_REPOS_DAYS)).strftime("%Y-%m-%d")
        search_url = (
            f"https://github.com/search?q=created%3A%3E%3D{since_date}"
            f"+stars%3A%3E%3D{NEW_REPOS_MIN_STARS}&type=repositories&s=stars&o=desc"
        )

        elements = [
            {
                "tag": "markdown",
                "content": (
                    f"<font color='grey'>筛选范围：近 {NEW_REPOS_DAYS} 天（{since_date} 至今）全新创建、"
                    f"已排除与主榜重复的仓库，按 Star 涨势精选 Top {len(new_repos)}。</font>"
                ),
            },
            {"tag": "hr"},
        ]

        for idx, repo in enumerate(new_repos, 1):
            elements.extend(self._build_repo_elements(repo, idx, is_new_section=True))
            if idx < len(new_repos):
                elements.append({"tag": "hr"})

        elements.append(self._build_button_row([
            (f"探索更多近 {NEW_REPOS_DAYS} 天新仓库", search_url, "primary"),
            ("Show HN 极客首发", "https://news.ycombinator.com/show", "default"),
        ]))

        elements.append(self._build_footer_markdown(now, model_info))

        return {
            "msg_type": "interactive",
            "card": {
                "schema": "2.0",
                "config": {"wide_screen_mode": True, "enable_forward": True},
                "header": {
                    "title": {"tag": "plain_text", "content": f"GitHub 开源{meta['label']} · 近 {NEW_REPOS_DAYS} 天新发布"},
                    "subtitle": {"tag": "plain_text", "content": "抢先捕捉刚刚发布、涨星最猛的早期新项目"},
                    "template": meta["new_color"],
                    "text_tag_list": [{
                        "tag": "text_tag",
                        "text": {"tag": "plain_text", "content": "新星雷达"},
                        "color": "turquoise",
                    }],
                },
                "body": {
                    "padding": "14px 16px 14px 16px",
                    "vertical_spacing": "10px",
                    "elements": elements,
                },
            },
        }

    def _build_repo_elements(self, repo, index, is_new_section=False):
        """构建单个项目的极简杂志风组件块：左右双列标题行 + 一句话摘要 + 灰字元信息 + 折叠亮点面板"""
        ai = repo.get("ai_analysis") or {}
        category = escape_md(ai.get("category") or repo.get("language") or "开源").replace("<", "").replace(">", "")
        one_liner = ai.get("one_liner") or ai.get("chinese_description") or repo.get("description") or "暂无简介"
        highlights = ai.get("highlights") or []
        audience = ai.get("audience") or ""

        lang = repo.get("language") or "Other"
        star_history_url = f"https://www.star-history.com/#{repo['name']}&Date"

        rank_str = f"{index:02d}"
        rank_color = "orange" if index <= 3 else "grey"
        tag_color = self._tag_color(category)

        # 右侧核心数据（右对齐，高亮涨星）
        if is_new_section:
            right_stats = f"**{repo['formatted_stars']}** ★  <font color='green'>**+{repo['formatted_today_stars']}/日**</font>"
        elif repo.get("today_stars", 0) > 0:
            right_stats = f"**{repo['formatted_stars']}** ★  <font color='green'>**+{repo['formatted_today_stars']}**</font>"
        else:
            right_stats = f"**{repo['formatted_stars']}** ★"

        # 灰色次要元信息（清爽无杂乱图标）
        meta_parts = [lang]
        if repo.get("created_label"):
            meta_parts.append(repo["created_label"])
        if repo.get("forks", 0) > 0:
            meta_parts.append(f"Fork {repo.get('formatted_forks', format_stars(repo['forks']))}")
        meta_line = f"<font color='grey'>{' · '.join(meta_parts)} · </font>[Star 曲线]({star_history_url})"

        block_elements = [
            # 第一行：左侧 排名 + 项目名 + 彩色胶囊标签；右侧 Star + 涨星
            {
                "tag": "column_set",
                "flex_mode": "none",
                "background_style": "default",
                "horizontal_spacing": "8px",
                "columns": [
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 7,
                        "vertical_align": "center",
                        "elements": [{
                            "tag": "markdown",
                            "content": f"<font color='{rank_color}'>**{rank_str}**</font>  **[{repo['name']}]({repo['url']})**  <text_tag color='{tag_color}'>{category}</text_tag>",
                        }],
                    },
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 3,
                        "vertical_align": "center",
                        "horizontal_align": "right",
                        "elements": [{
                            "tag": "markdown",
                            "text_align": "right",
                            "content": right_stats,
                        }],
                    },
                ],
            },
            # 第二行：核心一句话摘要 + 灰色元信息（视觉主次清晰）
            {
                "tag": "markdown",
                "content": f"{one_liner}\n{meta_line}",
            },
        ]

        # 第三行：可折叠亮点详情面板（默认收起，保持主视图极其清爽；感兴趣一键展开）
        detail_lines = []
        for hl in highlights[:2]:
            detail_lines.append(f"• {hl}")
        if audience:
            detail_lines.append(f"<font color='grey'>适用人群：{audience}</font>")

        if detail_lines:
            block_elements.append({
                "tag": "collapsible_panel",
                "expanded": False,
                "background_color": "grey",
                "border": {"color": "grey", "corner_radius": "6px"},
                "padding": "6px 10px 8px 10px",
                "vertical_spacing": "4px",
                "header": {
                    "title": {
                        "tag": "markdown",
                        "content": "<font color='grey'>展开核心亮点与适用场景</font>",
                    },
                    "padding": "2px 4px 2px 4px",
                },
                "elements": [{
                    "tag": "markdown",
                    "content": "\n".join(detail_lines),
                }],
            })

        return block_elements

    def _build_button_row(self, buttons):
        """构建并排的 JSON 2.0 跳转按钮行"""
        columns = []
        for label, url, btn_type in buttons:
            columns.append({
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [{
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": label},
                    "type": btn_type,
                    "width": "fill",
                    "behaviors": [{
                        "type": "open_url",
                        "default_url": url,
                    }],
                }],
            })
        return {
            "tag": "column_set",
            "flex_mode": "bisect",
            "horizontal_spacing": "10px",
            "columns": columns,
        }

    def _build_footer_markdown(self, now, model_info):
        """极简灰字底栏"""
        active_model = model_info.get("active_model", SILICONFLOW_MODEL)
        if model_info.get("fallback_triggered"):
            model_text = f"已自动切换免费模型：{active_model}"
        elif model_info.get("use_free_model"):
            model_text = f"免费模型模式：{active_model}"
        else:
            model_text = f"AI：{active_model}（额度耗尽自动切免费）"

        return {
            "tag": "markdown",
            "content": f"<font color='grey'>{model_text} · 更新于 {now.strftime('%H:%M')}</font>",
        }


# ==============================================================================
# 飞书推送模块
# ==============================================================================

class FeishuNotifier:
    """飞书机器人通知器（支持单卡/多卡独立推送，日志严格脱敏）"""

    def __init__(self):
        self.webhook_url = FEISHU_WEBHOOK_URL
        candidates = [self.webhook_url] + re.split(r"[,\r\n]", FEISHU_EXTRA_WEBHOOK_URLS)
        self.webhook_urls = list(dict.fromkeys(
            url.strip() for url in candidates if url.strip()
        ))
        self.message_type = FEISHU_MESSAGE_TYPE

    def send(self, content):
        """兼容发送：content 可以是字符串（Markdown/文本）或已构建好的飞书卡片 dict"""
        log("开始发送飞书消息...")

        try:
            if isinstance(content, dict):
                data = content
            elif self.message_type == "interactive":
                data = self._build_card_message(content)
            else:
                data = {"msg_type": "text", "content": {"text": content}}
        except Exception:
            log("飞书消息构建失败", "ERROR")
            return False

        if not self.webhook_urls:
            log("未配置飞书推送目标", "ERROR")
            return False

        succeeded = 0
        for index, webhook_url in enumerate(self.webhook_urls, 1):
            if self._send_one(webhook_url, data, index):
                succeeded += 1

        total = len(self.webhook_urls)
        success = succeeded == total
        log(
            f"飞书推送完成：成功 {succeeded}/{total}，失败 {total - succeeded}",
            "INFO" if success else "ERROR",
        )
        return success

    def send_cards(self, cards):
        """依次发送多张飞书卡片，全部成功返回 True"""
        if not cards:
            log("没有可发送的卡片内容", "ERROR")
            return False

        all_ok = True
        for i, card in enumerate(cards, 1):
            log(f"正在发送第 {i}/{len(cards)} 张飞书卡片...")
            ok = self.send(card)
            if not ok:
                all_ok = False
            if i < len(cards):
                time.sleep(1.5)
        return all_ok

    def _send_one(self, webhook_url, data, index):
        """日志仅包含目标序号，避免泄露 URL、异常详情或服务端响应。"""
        try:
            response = requests.post(
                webhook_url,
                json=data,
                headers={"Content-Type": "application/json"},
                timeout=15,
            )
            response.raise_for_status()
            result = response.json()

            if isinstance(result, dict) and (result.get("StatusCode") == 0 or result.get("code") == 0):
                log(f"飞书目标 {index} 发送成功")
                return True

            err_code = result.get("code", result.get("StatusCode", "unknown")) if isinstance(result, dict) else "invalid"
            log(f"飞书目标 {index} 发送失败：业务错误码={err_code}", "ERROR")
            return False
        except Exception:
            log(f"飞书目标 {index} 发送失败：请求或响应异常", "ERROR")
            return False

    def _build_card_message(self, markdown_content):
        """兼容字符串输入：封装为飞书交互卡片"""
        return {
            "msg_type": "interactive",
            "card": {
                "config": {"wide_screen_mode": True},
                "header": {
                    "title": {"tag": "plain_text", "content": "🚀 GitHub 热榜日报"},
                    "template": "blue",
                },
                "elements": [{
                    "tag": "div",
                    "text": {"tag": "lark_md", "content": markdown_content},
                }],
            },
        }


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    """主程序入口"""
    meta = get_edition_meta()
    log("=" * 60)
    log(f"GitHub 开源{meta['label']}机器人启动（免费模式={USE_FREE_MODEL}）")
    log("=" * 60)

    validate_env()

    try:
        crawler = GitHubTrendingCrawler()

        # 1. 爬取今日 GitHub Trending 飙升榜
        trending_raw = crawler.fetch_trending()
        if not trending_raw:
            log("未获取到 Trending 仓库数据，程序终止", "ERROR")
            sys.exit(1)

        trending_slice = trending_raw[:TRENDING_LIMIT]

        # 2. 挖掘近 7 天新发布的潜力黑马仓库（自动去重）
        new_repos_raw = crawler.fetch_new_rising_repos(
            exclude_names=[r["name"] for r in trending_slice],
            limit=NEW_REPOS_LIMIT,
        )

        # 3. AI 深度分析（支持主模型余额不足自动切换免费模型）
        summarizer = SiliconFlowSummarizer()
        analyzed_trending = summarizer.analyze_repos(trending_slice, limit=TRENDING_LIMIT, crawler=crawler)
        analyzed_new = (
            summarizer.analyze_repos(new_repos_raw, limit=NEW_REPOS_LIMIT, crawler=crawler)
            if new_repos_raw
            else []
        )

        # 4. 生成顶部本期风向总览
        overview = summarizer.summarize_overview(analyzed_trending, analyzed_new)

        # 5. 构建高颜值双卡片
        beautifier = AgentSkillsBeautifier()
        model_info = {
            "active_model": summarizer.active_model,
            "fallback_triggered": summarizer.fallback_triggered,
            "use_free_model": USE_FREE_MODEL,
        }
        cards = beautifier.build_cards(
            trending_repos=analyzed_trending,
            new_repos=analyzed_new,
            overview=overview,
            model_info=model_info,
        )

        # 6. 飞书推送
        notifier = FeishuNotifier()
        success = notifier.send_cards(cards)

        if success:
            log("=" * 60)
            log(f"✅ GitHub 开源{meta['label']}推送成功！（共发送 {len(cards)} 张卡片）")
            log("=" * 60)
            sys.exit(0)
        else:
            log("=" * 60)
            log("❌ GitHub 开源推送失败！")
            log("=" * 60)
            sys.exit(1)

    except Exception as e:
        log(f"程序执行出错：{str(e)}", "ERROR")
        import traceback
        log(traceback.format_exc(), "ERROR")
        sys.exit(1)


if __name__ == "__main__":
    main()
