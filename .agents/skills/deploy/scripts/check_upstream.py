#!/usr/bin/env python3
"""Check and optionally sync upstream ok-oldking/ok-script-app dependencies into ok-nsh."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
PYPROJECT_PATH = ROOT / "pyproject.toml"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
DEFAULT_REPO = "ok-oldking/ok-script-app"
TEMPLATE_REVIEW_FILES = ("main.py", "pyappify.yml", ".github/workflows/build.yml")


def _detect_windows_proxy() -> dict[str, str]:
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        value = os.environ.get(env_key, "").strip()
        if value:
            return {"http": value, "https": value}
    if sys.platform != "win32":
        return {}
    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
        if enabled and server:
            server = str(server).strip()
            if "=" in server:
                mapping = {}
                for part in server.split(";"):
                    scheme, _, addr = part.partition("=")
                    if scheme and addr:
                        mapping[scheme.lower()] = addr if "://" in addr else f"http://{addr}"
                if mapping:
                    return mapping
            proxy_url = server if "://" in server else f"http://{server}"
            return {"http": proxy_url, "https": proxy_url}
    except OSError:
        pass
    return {}


def _build_opener() -> urllib.request.OpenerDirector:
    proxies = _detect_windows_proxy()
    if proxies:
        return urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    return urllib.request.build_opener()


def _http_get_text(url: str, opener: urllib.request.OpenerDirector) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ok-nsh-upstream-check"})
    with opener.open(req, timeout=20) as resp:
        return resp.read().decode("utf-8")


def _read_local_upstream() -> tuple[str, str, str]:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    upstream = data.get("tool", {}).get("ok-nsh", {}).get("upstream", {})
    repo = str(upstream.get("repo") or DEFAULT_REPO)
    tag = str(upstream.get("tag") or "")
    ok_script = str(upstream.get("ok_script") or "")
    if not ok_script:
        for dep in data.get("project", {}).get("optional-dependencies", {}).get("qt", []):
            if m := re.match(r"ok-script(?:\[[^\]]+\])?==([^\s;]+)", dep.strip()):
                ok_script = m.group(1)
                break
    return repo, tag, ok_script


def _fetch_latest_release(repo: str, include_prerelease: bool, opener: urllib.request.OpenerDirector) -> dict:
    url = f"https://api.github.com/repos/{repo}/releases?per_page=10"
    try:
        releases = json.loads(_http_get_text(url, opener))
        for release in releases:
            if release.get("draft"):
                continue
            if not include_prerelease and release.get("prerelease"):
                continue
            return release
    except Exception:
        if include_prerelease:
            raise
        # Fallback to GitHub web redirect (no REST API rate limit).
        req = urllib.request.Request(
            f"https://github.com/{repo}/releases/latest",
            headers={"User-Agent": "ok-nsh-upstream-check"},
        )
        with opener.open(req, timeout=20) as resp:
            final_url = resp.geturl()
        marker = "/releases/tag/"
        if marker in final_url:
            tag = final_url.split(marker, 1)[1].split("?", 1)[0].strip("/")
            if tag:
                return {"tag_name": tag}
        raise
    raise RuntimeError(f"No matching release found in {repo}")


def _extract_qt_deps_and_ok_version(pyproject_text: str) -> tuple[list[str], str]:
    data = tomllib.loads(pyproject_text)
    qt_deps = list(data.get("project", {}).get("optional-dependencies", {}).get("qt", []))
    ok_ver = ""
    for dep in qt_deps:
        if m := re.match(r"ok-script(?:\[[^\]]+\])?==([^\s;]+)", dep.strip()):
            ok_ver = m.group(1)
            break
    return qt_deps, ok_ver


def _update_pyproject(repo: str, tag: str, ok_script: str, qt_deps: list[str]) -> None:
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    deps_block = "qt = [\n" + "".join(f'    "{dep}",\n' for dep in qt_deps) + "]"
    new_text, count = re.subn(r"qt\s*=\s*\[[^\]]*\]", deps_block, text, count=1, flags=re.S)
    if count != 1:
        raise RuntimeError("Could not locate [project.optional-dependencies] qt block in pyproject.toml")

    upstream_block = (
        "[tool.ok-nsh.upstream]\n"
        f'repo = "{repo}"\n'
        f'tag = "{tag}"\n'
        f'ok_script = "{ok_script}"'
    )
    if "[tool.ok-nsh.upstream]" in new_text:
        new_text = re.sub(
            r"\[tool\.ok-nsh\.upstream\][\s\S]*?(?=\n\[|\Z)",
            upstream_block,
            new_text,
            count=1,
        )
    else:
        new_text = new_text.rstrip() + "\n\n" + upstream_block + "\n"
    PYPROJECT_PATH.write_text(new_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check whether ok-nsh matches the latest upstream ok-script-app release (default).")
    mode.add_argument("--apply", action="store_true", help="Update pyproject.toml and requirements.txt from the latest upstream ok-script-app release.")
    parser.add_argument("--include-prerelease", action="store_true", help="Allow matching upstream prereleases.")
    args = parser.parse_args()

    repo, local_tag, local_ok = _read_local_upstream()
    opener = _build_opener()
    try:
        release = _fetch_latest_release(repo, args.include_prerelease, opener)
        upstream_tag = str(release["tag_name"])
        raw_base = f"https://raw.githubusercontent.com/{repo}/{upstream_tag}"
        upstream_pyproject = _http_get_text(f"{raw_base}/pyproject.toml", opener)
        qt_deps, upstream_ok = _extract_qt_deps_and_ok_version(upstream_pyproject)
    except Exception as error:
        print(f"ERROR: failed to query upstream {repo}: {error}", file=sys.stderr)
        return 1

    print(f"Upstream repo:    {repo}")
    print(f"Local baseline:   {local_tag or '(unset)'} (ok-script=={local_ok or 'unknown'})")
    print(f"Latest upstream:  {upstream_tag} (ok-script=={upstream_ok or 'unknown'})")

    if local_tag == upstream_tag and (not upstream_ok or local_ok == upstream_ok):
        print("STATUS: UP_TO_DATE")
        return 0

    if not args.apply:
        print("STATUS: OUTDATED (run with --apply to sync pyproject.toml and requirements.txt)")
        return 2

    upstream_requirements = _http_get_text(f"{raw_base}/requirements.txt", opener)
    REQUIREMENTS_PATH.write_text(upstream_requirements, encoding="utf-8", newline="\n")
    _update_pyproject(repo, upstream_tag, upstream_ok, qt_deps)
    print(f"STATUS: UPDATED to {upstream_tag} (ok-script=={upstream_ok})")
    print("NOTE: Please also review upstream template changes in:", ", ".join(TEMPLATE_REVIEW_FILES))
    print("NOTE: Refresh local .venv dependencies and run .\\run_tests.ps1 before tagging/releasing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
