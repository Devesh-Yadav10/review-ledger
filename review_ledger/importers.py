"""Import the review comments of a GitHub pull request into a ``review-findings/1`` record.

The comments come from the saved output of ``gh api repos/OWNER/REPO/pulls/N/comments
--paginate``. The file holds either one JSON list or several JSON lists back to back (one per
page). Replies (``in_reply_to_id`` is set) are never findings; they are counted in the summary
line. No network call is made.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from review_ledger._security import SecretFilter, checked_path, terminal_text
from review_ledger.brief import _atomic_write_text

_MAX_CLAIM_CHARS = 1000
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->|<!--", re.DOTALL | re.IGNORECASE)
_DETAILS_RE = re.compile(r"<details\b[^>]*>.*?</details>|<details\b[^>]*>", re.DOTALL | re.IGNORECASE)


def load_comments(path: Path) -> list[dict[str, Any]]:
    """Read a saved ``gh api ... --paginate`` output: one JSON list, or several concatenated lists."""
    from review_ledger import triage

    try:
        text = checked_path(path).read_bytes().decode("utf-8")
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise triage.FormatError(f"{path}: cannot read comments JSON ({exc})") from None
    decoder = json.JSONDecoder()
    comments: list[dict[str, Any]] = []
    idx = 0
    while True:
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError as exc:
            raise triage.FormatError(
                f"{path}: invalid JSON at character {idx + exc.pos}: {exc.msg}"
            ) from None
        if not isinstance(obj, list):
            raise triage.FormatError(
                f"{path}: expected a JSON list of comments at character {idx}, got {type(obj).__name__}"
            )
        for comment in obj:
            if not isinstance(comment, dict):
                raise triage.FormatError(f"{path}: comment {len(comments)} is not an object")
            comments.append(comment)
        idx = end
    return comments


def _parse_comment(raw: dict[str, Any], path: Path, index: int) -> dict[str, Any]:
    """Validate one non-reply comment and return it as a plain dict of fields."""
    from review_ledger import triage

    where = f"{path}: comments[{index}]"
    cid = raw.get("id")
    if isinstance(cid, bool) or not isinstance(cid, int):
        raise triage.FormatError(f"{where}: 'id' must be an integer")
    user = raw.get("user")
    if not isinstance(user, dict) or not isinstance(user.get("login"), str) or not user["login"].strip():
        raise triage.FormatError(f"{where}: user.login must be a non-empty string")
    login = user["login"]
    body = raw.get("body")
    if not isinstance(body, str) or not body.strip():
        raise triage.FormatError(f"{where}: body must be a non-empty string")
    commit_id = raw.get("original_commit_id")
    if not isinstance(commit_id, str) or not commit_id.strip():
        raise triage.FormatError(f"{where}: original_commit_id must be a non-empty string")
    pth = raw.get("path")
    if not isinstance(pth, str) or not pth.strip():
        raise triage.FormatError(f"{where}: path must be a non-empty string")
    start = raw.get("original_start_line")
    end = raw.get("original_line")
    if start is not None and (isinstance(start, bool) or not isinstance(start, int) or start < 1):
        raise triage.FormatError(f"{where}: original_start_line must be a positive integer or null")
    if end is not None and (isinstance(end, bool) or not isinstance(end, int) or end < 1):
        raise triage.FormatError(f"{where}: original_line must be a positive integer or null")
    if start is not None and end is not None and start > end:
        raise triage.FormatError(
            f"{where}: original_start_line ({start}) is after original_line ({end})"
        )
    return {
        "id": cid,
        "index": index,
        "login": login,
        "body": body,
        "commit_id": commit_id,
        "path": pth,
        "start": start,
        "end": end,
    }


def _file_line(item: dict[str, Any]) -> str:
    """Return the ``file_line`` of one parsed comment (``path``, ``path:line`` or ``path:a-b``)."""
    if item["end"] is not None:
        if item["start"] is not None and item["start"] != item["end"]:
            return f"{item['path']}:{item['start']}-{item['end']}"
        return f"{item['path']}:{item['end']}"
    if item["start"] is not None:
        return f"{item['path']}:{item['start']}"
    return item["path"]


def _clean_claim(body: str) -> str:
    """Remove HTML comments and <details> blocks, shorten whitespace, and cut at 1000+ '...'."""
    text = _HTML_COMMENT_RE.sub(" ", body)
    text = _DETAILS_RE.sub(" ", text)
    text = " ".join(text.split())
    if len(text) > _MAX_CLAIM_CHARS:
        text = text[:_MAX_CLAIM_CHARS].rstrip() + "..."
    return text


def _first_suggestion(body: str) -> str | None:
    """Return the content of the first ```suggestion fenced block, or ``None``."""
    from review_ledger import triage

    blocks, _ = triage._scan_fenced_blocks(body)
    for block in blocks:
        if block.lang == "suggestion":
            return block.content.rstrip("\n")
    return None


def build_document(
    comments: list[dict[str, Any]],
    *,
    path: Path,
    review_id: str,
    author: str | None,
    commit: str | None,
    severity: str,
) -> tuple[dict[str, Any], int]:
    """Build the ``review-findings/1`` document and return ``(document, replies_left_out)``.

    Raises ``triage.FormatError`` for a balanced input the command cannot turn into one record:
    missing author choice, comments on more than one commit, an author with no matching comments,
    or no findings at all.
    """
    from review_ledger import triage

    items: list[dict[str, Any]] = []
    replies = 0
    for index, raw in enumerate(comments):
        if raw.get("in_reply_to_id") is not None:
            replies += 1
            continue
        user = raw.get("user")
        if author is not None and (user is None or (isinstance(user, dict) and user.get("login") != author)):
            continue
        commit_id = raw.get("original_commit_id")
        if (
            commit is not None
            and isinstance(commit_id, str)
            and not commit_id.lower().startswith(commit.lower())
        ):
            continue
        items.append(_parse_comment(raw, path, index))
    if not items:
        if author is not None and commit is not None:
            raise triage.FormatError(f"no comments by author {author!r} on commit {commit!r}")
        if author is not None:
            raise triage.FormatError(f"no comments by author {author!r}")
        if commit is not None:
            raise triage.FormatError(f"no comments on commit {commit!r}")
        raise triage.FormatError("no findings to import (no non-reply comments)")

    commits: list[str] = []
    for item in items:
        if item["commit_id"] not in commits:
            commits.append(item["commit_id"])
    if len(commits) > 1:
        raise triage.FormatError(
            "comments on more than one commit "
            f"(pass --commit to pick one): {', '.join(commits)}"
        )

    if author is None:
        counts: dict[str, int] = {}
        for item in items:
            counts[item["login"]] = counts.get(item["login"], 0) + 1
        if len(counts) > 1:
            listing = ", ".join(f"{login} ({n})" for login, n in counts.items())
            raise triage.FormatError(f"comments by several authors, pass --author to pick one: {listing}")

    secrets = SecretFilter()
    findings: list[dict[str, Any]] = []
    files: list[str] = []
    for item in items:
        where = f"{path}: comments[{item['index']}]"
        item["path"] = secrets.text(item["path"])
        claim = secrets.text(_clean_claim(item["body"]))
        if not claim:
            raise triage.FormatError(
                f"{where}: body is empty after removing HTML comments and details blocks"
            )
        if item["path"] not in files:
            files.append(item["path"])
        patch = _first_suggestion(item["body"])
        findings.append(
            {
                "finding_id": f"C{item['id']}",
                "file_line": _file_line(item),
                "severity": severity,
                "claim": claim,
                "verdict": "defect",
                "patch": secrets.text(patch) if patch is not None else None,
            }
        )
    doc = {
        "schema": triage.FINDINGS_SCHEMA,
        "review_id": review_id,
        "reader": secrets.text(items[0]["login"]),
        "subject": {"commit": commits[0], "files": files},
        "findings": findings,
    }
    return doc, replies


def register_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the ``import-comments`` subcommand to the ``triage`` group."""
    from review_ledger import triage

    p = subparsers.add_parser(
        "import-comments",
        help="import the review comments of a GitHub pull request into a review-findings/1 record",
    )
    p.add_argument(
        "comments",
        type=Path,
        help="saved output of 'gh api repos/OWNER/REPO/pulls/N/comments --paginate'",
    )
    p.add_argument("--id", required=True, help="review_id of the findings record to write")
    p.add_argument(
        "--author",
        help="login whose comments to import (default: the only author present)",
    )
    p.add_argument(
        "--commit",
        help="commit to import (prefix ok; required when the comments span more than one commit)",
    )
    p.add_argument(
        "--severity",
        choices=triage.SEVERITIES,
        default="medium",
        help="severity of every imported finding (default: medium)",
    )
    p.add_argument("-o", "--out", type=Path, required=True, help="findings record to write")


def dispatch(args: argparse.Namespace) -> int:
    """Run ``triage import-comments``; exit 0 on success, 1 on error."""
    from review_ledger import triage

    try:
        if not triage.ID_RE.fullmatch(args.id):
            raise triage.FormatError(f"--id must be a short id: {args.id!r}")
        comments = load_comments(args.comments)
        doc, replies = build_document(
            comments,
            path=args.comments,
            review_id=args.id,
            author=args.author,
            commit=args.commit,
            severity=args.severity,
        )
        out = Path(args.out)
        if os.path.lexists(out):
            raise triage.FormatError(f"{out}: output file already exists")
        triage.validate(doc)
        _atomic_write_text(out, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        n = len(doc["findings"])
        short = str(doc["subject"]["commit"])[:7]
        print(
            terminal_text(
                f"imported {n} {'finding' if n == 1 else 'findings'} by {doc['reader']} "
                f"on commit {short} ({replies} {'reply' if replies == 1 else 'replies'} left out)"
            )
        )
        return 0
    except (triage.FormatError, ValueError, OSError) as exc:
        print(terminal_text(f"error: {exc}"), file=sys.stderr)
        return 1
