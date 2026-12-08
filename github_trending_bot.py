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
NEW_REPOS_DAYS = int(os.getenv("NEW_REPOS_DAYS", "30"))
FRESH_REPOS_DAYS = int(os.getenv("FRESH_REPOS_DAYS", "7"))
FRESH_REPOS_MIN_STARS = int(os.getenv("FRESH_REPOS_MIN_STARS", "50"))
NEW_REPOS_MIN_STARS = int(os.getenv("NEW_REPOS_MIN_STARS", "300"))
MIN_FORKS_QUALITY = int(os.getenv("MIN_FORKS_QUALITY", "5"))

# 48 小时智能去重配置（避免连续几天刷屏同一批仓库，但若持续暴涨会再次提醒）
HISTORY_FILE = os.getenv("HISTORY_FILE", ".cache/pushed_history.json")
DEDUP_HOURS = int(os.getenv("DEDUP_HOURS", "48"))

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


def days_ago_label(created_at_iso, short=False):
    """将 ISO 时间转换为可读的发布时间标签"""
    if not created_at_iso:
        return ""
    try:
        dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00")).astimezone(BEIJING_TZ)
        delta_days = (beijing_now().date() - dt.date()).days
        if delta_days <= 0:
            return "今天发布" if short else f"今天发布 ({dt.strftime('%m-%d')})"
        if delta_days == 1:
            return "昨天发布" if short else f"昨天发布 ({dt.strftime('%m-%d')})"
        if short:
            return f"{delta_days}天前"
        return f"{delta_days} 天前 ({dt.strftime('%Y-%m-%d')})"
    except Exception:
        return created_at_iso[:10]


def repo_age_days(created_at_iso):
    """返回仓库创建至今的天数，无法解析时返回 None"""
    if not created_at_iso:
        return None
    try:
        dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00")).astimezone(BEIJING_TZ)
        return max(0, (beijing_now().date() - dt.date()).days)
    except Exception:
        return None


def load_push_history(path=HISTORY_FILE):
    """读取近期已推送记录，自动清理超过 72 小时的旧条目"""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        now_ts = time.time()
        return {
            k.lower(): v
            for k, v in data.items()
            if isinstance(v, dict) and now_ts - float(v.get("ts", 0)) <= 72 * 3600
        }
    except Exception as e:
        log(f"读取去重历史失败（将忽略）：{str(e)}", "DEBUG")
        return {}


def save_push_history(history, repos, path=HISTORY_FILE):
    """保存本次推送记录，用于下次 48 小时智能去重"""
    if not path:
        return
    try:
        now_ts = time.time()
        updated = {
            k.lower(): v
            for k, v in (history or {}).items()
            if isinstance(v, dict) and now_ts - float(v.get("ts", 0)) <= 72 * 3600
        }
        for r in repos:
            key = r["name"].lower()
            updated[key] = {"ts": now_ts, "stars": int(r.get("stars", 0))}
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log(f"保存去重历史失败（不影响推送）：{str(e)}", "DEBUG")


def select_with_dedup(candidates, limit, history, dedup_hours=DEDUP_HOURS):
    """
    智能挑选 Top N：
    1. 优先挑选近 dedup_hours 内未推送过的新面孔，以及虽然推过但再次暴涨 (+800 星或 +45%) 的超级黑马
    2. 若候选不足 limit，则从剩余最高热候选中平滑补齐，保证每期内容饱满
    """
    now_ts = time.time()
    fresh = []
    backfill = []

    for repo in candidates:
        key = repo["name"].lower()
        prev = (history or {}).get(key)
        if prev and (now_ts - float(prev.get("ts", 0))) < dedup_hours * 3600:
            prev_stars = int(prev.get("stars", 0))
            curr_stars = int(repo.get("stars", 0))
            delta = curr_stars - prev_stars
            is_re_surge = delta >= 800 or (prev_stars > 0 and curr_stars >= prev_stars * 1.45)
            if is_re_surge:
                repo["surge_tag"] = "持续暴涨"
                fresh.append(repo)
            else:
                backfill.append(repo)
        else:
            fresh.append(repo)

    selected = fresh[:limit]
    if len(selected) < limit:
        selected.extend(backfill[: limit - len(selected)])
    return selected


# ==============================================================================
# 爬虫模块 - 收藏热度暴涨榜 + 30天极速上升新星雷达 + 稳定 README 拉取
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

    def fetch_trending(self, since=None):
        """爬取指定周期（daily/weekly）的 GitHub Trending 数据"""
        target_since = since or self.since
        log(f"开始爬取 GitHub Trending (since={target_since})...")

        for attempt in range(self.max_retries):
            try:
                params = {"since": target_since}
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

                repos = self._parse_html(response.text, since=target_since)
                log(f"成功爬取 {len(repos)} 个 Trending ({target_since}) 仓库")
                return repos

            except Exception as e:
                log(f"爬取失败（尝试 {attempt + 1}/{self.max_retries}）：{str(e)}", "ERROR")
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)
                    log(f"等待 {wait_time} 秒后重试...", "INFO")
                    time.sleep(wait_time)

        log(f"Trending ({target_since}) 爬取全部失败", "ERROR")
        return []

    def fetch_hot_surge_repos(self):
        """
        融合每日 + 每周 Trending，按「真实今日新增收藏 + 爆发增速 + 周热度」重排，
        彻底剔除只涨十几颗星的老牌工具，把真正收藏暴涨的项目顶到前面。
        """
        daily_repos = self.fetch_trending(since="daily")
        weekly_repos = self.fetch_trending(since="weekly")

        merged = {}
        for r in daily_repos:
            key = r["name"].lower()
            r["weekly_stars"] = 0
            merged[key] = r

        for r in weekly_repos:
            key = r["name"].lower()
            w_stars = r.get("period_stars", 0)
            if key in merged:
                merged[key]["weekly_stars"] = w_stars
            else:
                # 仅在周榜出现、但本周收藏暴涨极高的项目（估算日均增量）
                est_daily = max(1, round(w_stars / 7))
                r["weekly_stars"] = w_stars
                r["today_stars"] = est_daily
                r["formatted_today_stars"] = format_stars(est_daily)
                r["from_weekly"] = True
                merged[key] = r

        ranked = list(merged.values())
        for r in ranked:
            stars = max(int(r.get("stars", 0)), 1)
            today = int(r.get("today_stars", 0))
            weekly = int(r.get("weekly_stars", 0))
            # 热度暴涨综合分：以今日新增收藏为主，叠加爆发倍率（新星相对涨速）与周热度
            surge_ratio_bonus = 350.0 * min(1.0, today / max(stars, 250))
            r["heat_score"] = today * 1.0 + weekly * 0.12 + surge_ratio_bonus

        ranked.sort(key=lambda r: (r["heat_score"], r.get("today_stars", 0), r.get("stars", 0)), reverse=True)
        # 优先过滤掉今日涨星极低 (<80) 的沉闷老项目；若不够则自动放宽
        high_heat = [r for r in ranked if r.get("today_stars", 0) >= 80 or r.get("weekly_stars", 0) >= 800]
        result = high_heat if len(high_heat) >= TRENDING_LIMIT else ranked
        log(f"热度重排完成：候选 {len(ranked)} 个，高热精选池 {len(result)} 个")
        return result

    def _search_new_window(self, days, min_stars, per_page=25):
        """查询近 days 天内新建、收藏达到 min_stars 的非 Fork 仓库"""
        since_date = (beijing_now() - timedelta(days=days)).strftime("%Y-%m-%d")
        query_parts = [
            f"created:>={since_date}",
            f"stars:>={min_stars}",
            "fork:false",
        ]
        if self.language:
            query_parts.append(f"language:{self.language}")
        query = " ".join(query_parts)

        log(f"挖掘近 {days} 天新星仓库（query: {query}）...")
        resp = requests.get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": per_page},
            headers=self.api_headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("items", [])

    def fetch_new_rising_repos(self, exclude_names=None, limit=None):
        """
        双时间窗挖掘「上升最快的新星项目」：
        - 窗口 1：近 7 天全新发布（>=50 Stars），抢先捕捉刚爆火的黑马
        - 窗口 2：近 30 天内新发布（>=300 Stars），捕捉持续走高、收藏热度极高的新星
        叠加防刷星质量过滤（Fork >= 5）并按「日均涨星速度」降序排列。
        """
        limit = limit or NEW_REPOS_LIMIT
        exclude_set = {n.lower() for n in (exclude_names or [])}

        raw_items = {}
        windows = [
            (FRESH_REPOS_DAYS, FRESH_REPOS_MIN_STARS, 25),
            (NEW_REPOS_DAYS, NEW_REPOS_MIN_STARS, 25),
        ]
        for days, min_stars, per_page in windows:
            try:
                for item in self._search_new_window(days, min_stars, per_page=per_page):
                    full_name = item.get("full_name", "")
                    if full_name:
                        raw_items[full_name.lower()] = item
            except Exception as e:
                log(f"挖掘近 {days} 天新星失败：{str(e)}", "WARNING")

        if not raw_items:
            return []

        now_utc = datetime.now(timezone.utc)
        candidates = []
        for item in raw_items.values():
            full_name = item.get("full_name", "")
            if not full_name or full_name.lower() in exclude_set:
                continue
            if item.get("archived") or item.get("disabled"):
                continue

            stars = int(item.get("stargazers_count", 0))
            forks = int(item.get("forks_count", 0))
            desc = (item.get("description") or "").strip()

            # 轻量防刷星/空壳过滤：要求有一定真实社区 Fork 或极高收藏
            if forks < MIN_FORKS_QUALITY and stars < 500:
                continue
            if not desc and stars < 300:
                continue

            created_at = item.get("created_at", "")
            age_days_float = 1.0
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                age_hours = max(24.0, (now_utc - dt).total_seconds() / 3600.0)
                age_days_float = age_hours / 24.0
            except Exception:
                pass

            avg_daily = max(1, round(stars / age_days_float))
            # 综合上升速度分：日均涨星为主 + 总收藏热度加权
            velocity_score = avg_daily * 1.0 + stars * 0.08

            candidates.append({
                "name": full_name,
                "author": (item.get("owner") or {}).get("login", ""),
                "project_name": item.get("name", ""),
                "url": item.get("html_url", f"https://github.com/{full_name}"),
                "description": desc,
                "language": item.get("language") or "Other",
                "stars": stars,
                "forks": forks,
                "today_stars": avg_daily,
                "velocity_score": velocity_score,
                "formatted_stars": format_stars(stars),
                "formatted_forks": format_stars(forks),
                "formatted_today_stars": format_stars(avg_daily),
                "created_at": created_at,
                "created_label": days_ago_label(created_at),
                "topics": (item.get("topics") or [])[:5],
                "is_new_release": True,
            })

        candidates.sort(key=lambda r: (r["velocity_score"], r["today_stars"], r["stars"]), reverse=True)
        log(f"双时间窗共筛选出 {len(candidates)} 个高质量上升新星候选")
        return candidates[: max(limit * 3, 15)]

    def _parse_html(self, html, since="daily"):
        """解析 HTML 提取仓库信息"""
        soup = BeautifulSoup(html, "lxml")
        repos = []

        for article in soup.find_all("article", class_="Box-row"):
            try:
                repo = self._extract_repo_info(article, since=since)
                if repo:
                    repos.append(repo)
            except Exception as e:
                log(f"解析仓库信息失败：{str(e)}", "WARNING")
        return repos

    def _extract_repo_info(self, article, since="daily"):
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
        period_stars = 0
        if today_stars_element:
            txt = today_stars_element.get_text().strip()
            m = re.search(r"([\d,]+)\s+stars", txt)
            if m:
                period_stars = format_number(m.group(1))

        today_stars = period_stars if since == "daily" else max(1, round(period_stars / 7))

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
            "period_stars": period_stars,
            "weekly_stars": period_stars if since == "weekly" else 0,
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
            # 顶部 2 列精简概览（适配手机窄屏，不挤压换行）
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
                            "content": f"<font color='grey'>今日涨星王</font>\n<font color='orange'>**+{top_gainer['formatted_today_stars']}**</font>  {top_gainer_short}",
                        }],
                    },
                    {
                        "tag": "column",
                        "width": "weighted",
                        "weight": 1,
                        "vertical_align": "center",
                        "elements": [{
                            "tag": "markdown",
                            "content": f"<font color='grey'>本期热词</font>\n**{overview.get('hot_keywords', '开源趋势')}**",
                        }],
                    },
                ],
            },
        ]

        if overview.get("trend_summary"):
            elements.append({
                "tag": "markdown",
                "content": f"> <font color='grey'>风向｜</font>{overview['trend_summary']}",
            })

        elements.append({"tag": "hr"})

        # 逐条项目区块
        for idx, repo in enumerate(trending_repos, 1):
            elements.extend(self._build_repo_elements(repo, idx, is_new_section=False))
            if idx < len(trending_repos):
                elements.append({"tag": "hr"})

        # 底部双按钮并排（简短文案适配手机屏）
        elements.append(self._build_button_row([
            ("GitHub 原榜", "https://github.com/trending", "primary"),
            ("Trendshift 实时榜", "https://trendshift.io", "default"),
        ]))

        elements.append(self._build_footer_markdown(now, model_info))

        return {
            "msg_type": "interactive",
            "card": {
                "schema": "2.0",
                "config": {"wide_screen_mode": True, "enable_forward": True},
                "header": {
                    "title": {"tag": "plain_text", "content": f"GitHub 开源{meta['label']} · 收藏热度暴涨榜"},
                    "subtitle": {"tag": "plain_text", "content": f"{now.strftime('%Y-%m-%d %H:%M')} · 按今日新增收藏与热度实打实重排"},
                    "template": meta["trending_color"],
                    "text_tag_list": [{
                        "tag": "text_tag",
                        "text": {"tag": "plain_text", "content": f"高热 Top {len(trending_repos)}"},
                        "color": "orange",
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
                    f"<font color='grey'>双窗口挖掘近 {FRESH_REPOS_DAYS} 天黑马 + 近 {NEW_REPOS_DAYS} 天爆火新星，"
                    f"过滤低互动空壳、48 小时智能去重，按日均涨星速度精选 Top {len(new_repos)}。</font>"
                ),
            },
            {"tag": "hr"},
        ]

        for idx, repo in enumerate(new_repos, 1):
            elements.extend(self._build_repo_elements(repo, idx, is_new_section=True))
            if idx < len(new_repos):
                elements.append({"tag": "hr"})

        elements.append(self._build_button_row([
            (f"近 {NEW_REPOS_DAYS} 天全部新星", search_url, "primary"),
            ("Show HN 首发", "https://news.ycombinator.com/show", "default"),
        ]))

        elements.append(self._build_footer_markdown(now, model_info))

        return {
            "msg_type": "interactive",
            "card": {
                "schema": "2.0",
                "config": {"wide_screen_mode": True, "enable_forward": True},
                "header": {
                    "title": {"tag": "plain_text", "content": f"GitHub 开源{meta['label']} · 极速上升新星榜"},
                    "subtitle": {"tag": "plain_text", "content": f"近 {NEW_REPOS_DAYS} 天内新发布 · 按日均涨星速度精选"},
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
        """移动端优先的单列垂直排版：彻底避免手机端分列挤压换行，桌面与手机同样清爽"""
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

        # 第一行：排名 + 仓库直达链接 + 原生彩色胶囊标签（全宽展示，绝不挤压）
        surge_badge = ""
        if repo.get("surge_tag"):
            surge_badge = f" <text_tag color='red'>{repo['surge_tag']}</text_tag>"
        elif not is_new_section and repo.get("today_stars", 0) >= 800:
            surge_badge = " <text_tag color='red'>今日爆火</text_tag>"

        title_line = (
            f"<font color='{rank_color}'>**{rank_str}**</font>  "
            f"**[{repo['name']}]({repo['url']})**  "
            f"<text_tag color='{tag_color}'>{category}</text_tag>{surge_badge}"
        )

        # 第二行：极简一行指标（确保手机单行展示不折行）
        age_days = repo_age_days(repo.get("created_at", ""))
        short_age = days_ago_label(repo.get("created_at", ""), short=True)

        primary_stats = [f"**{repo['formatted_stars']}** ★"]
        secondary_stats = []
        if is_new_section:
            primary_stats.append(f"<font color='green'>**+{repo['formatted_today_stars']}/日**</font>")
            if short_age:
                secondary_stats.append(f"<font color='orange'>{short_age}</font>")
        else:
            if repo.get("from_weekly"):
                primary_stats.append(f"<font color='green'>**+{format_stars(repo.get('weekly_stars', 0))} 本周**</font>")
            elif repo.get("today_stars", 0) > 0:
                primary_stats.append(f"<font color='green'>**+{repo['formatted_today_stars']} 今日**</font>")
            # 仅对 30 天内的新项目展示新发布标识，避免出现“854天前发布”挤爆手机屏
            if age_days is not None and age_days <= 30 and short_age:
                secondary_stats.append(f"<font color='orange'>{short_age}</font>")

        secondary_stats.append(f"<font color='grey'>{lang}</font>")
        secondary_stats.append(f"[趋势]({star_history_url})")
        stats_line = (
            "  ".join(primary_stats)
            + "  <font color='grey'>·</font>  "
            + " <font color='grey'>·</font> ".join(secondary_stats)
        )

        block_elements = [
            {
                "tag": "markdown",
                "content": f"{title_line}\n{stats_line}\n{one_liner}",
            },
        ]

        # 折叠面板：收纳深度亮点、适用人群与次要元信息（Fork、精确创建日期）
        detail_lines = []
        for hl in highlights[:2]:
            detail_lines.append(f"• {hl}")

        extra_meta = []
        if audience:
            extra_meta.append(f"适用：{audience}")
        if repo.get("forks", 0) > 0:
            extra_meta.append(f"Fork {repo.get('formatted_forks', format_stars(repo['forks']))}")
        if repo.get("created_at"):
            extra_meta.append(f"创建于 {repo['created_at'][:10]}")
        if extra_meta:
            detail_lines.append(f"<font color='grey'>{' · '.join(extra_meta)}</font>")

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
        history = load_push_history()

        # 1. 抓取今日 + 本周 GitHub Trending 并按「今日新增收藏 + 爆发热度」重排，叠加 48h 智能去重
        hot_candidates = crawler.fetch_hot_surge_repos()
        if not hot_candidates:
            log("未获取到 Trending 仓库数据，程序终止", "ERROR")
            sys.exit(1)

        trending_slice = select_with_dedup(hot_candidates, TRENDING_LIMIT, history)

        # 2. 双窗口挖掘近 7 天黑马 + 近 30 天极速上升新星（排除主榜重复 + 48h 智能去重）
        new_candidates = crawler.fetch_new_rising_repos(
            exclude_names=[r["name"] for r in trending_slice],
            limit=NEW_REPOS_LIMIT,
        )
        new_repos_slice = select_with_dedup(new_candidates, NEW_REPOS_LIMIT, history)

        # 3. AI 深度分析（支持主模型余额不足自动切换免费模型）
        summarizer = SiliconFlowSummarizer()
        analyzed_trending = summarizer.analyze_repos(trending_slice, limit=TRENDING_LIMIT, crawler=crawler)
        analyzed_new = (
            summarizer.analyze_repos(new_repos_slice, limit=NEW_REPOS_LIMIT, crawler=crawler)
            if new_repos_slice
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
            save_push_history(history, analyzed_trending + analyzed_new)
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
