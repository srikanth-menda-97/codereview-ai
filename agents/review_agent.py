import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from config.settings import Settings
from core.diff_parser import ParsedDiff


class Severity(str, Enum):
    CRITICAL = "critical"   # Security vulnerabilities, data loss risks, breaking changes
    WARNING = "warning"     # Bugs, performance issues, logic errors
    SUGGESTION = "suggestion"  # Style, best practices, readability
    NITPICK = "nitpick"     # Minor formatting, naming conventions


@dataclass
class ReviewFinding:
    """A single finding from the code review."""

    file: str
    line: Optional[int]
    severity: Severity
    category: str       # e.g., "security", "performance", "error-handling", "style"
    title: str
    description: str
    suggestion: Optional[str] = None  # Suggested fix or improvement

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "line": self.line,
            "severity": self.severity.value,
            "category": self.category,
            "title": self.title,
            "description": self.description,
            "suggestion": self.suggestion,
        }


@dataclass
class ReviewResult:
    """Complete review output for a PR."""

    pr_number: int
    pr_title: str
    summary: str
    findings: list[ReviewFinding] = field(default_factory=list)
    overall_risk: str = "low"  # low, medium, high
    recommended_action: str = "approve"  # approve, request_changes, discuss

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.CRITICAL)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.WARNING)

    def to_dict(self) -> dict:
        return {
            "pr_number": self.pr_number,
            "pr_title": self.pr_title,
            "summary": self.summary,
            "overall_risk": self.overall_risk,
            "recommended_action": self.recommended_action,
            "findings_count": len(self.findings),
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        """Format review as a readable Markdown report."""
        lines = []
        lines.append(f"# Code Review: PR #{self.pr_number} — {self.pr_title}")
        lines.append(f"\n## Summary\n{self.summary}")
        lines.append(f"\n**Overall Risk:** {self.overall_risk.upper()}")
        lines.append(f"**Recommended Action:** {self.recommended_action.replace('_', ' ').title()}")
        lines.append(
            f"**Findings:** {len(self.findings)} total "
            f"({self.critical_count} critical, {self.warning_count} warnings)"
        )

        if self.findings:
            lines.append("\n## Findings\n")
            for i, finding in enumerate(self.findings, 1):
                icon = {
                    "critical": "🔴",
                    "warning": "🟡",
                    "suggestion": "🔵",
                    "nitpick": "⚪",
                }[finding.severity.value]

                lines.append(f"### {icon} {i}. {finding.title}")
                lines.append(f"**File:** `{finding.file}`" + (f" (line {finding.line})" if finding.line else ""))
                lines.append(f"**Severity:** {finding.severity.value} | **Category:** {finding.category}")
                lines.append(f"\n{finding.description}")
                if finding.suggestion:
                    lines.append(f"\n**Suggested fix:** {finding.suggestion}")
                lines.append("")

        return "\n".join(lines)


REVIEW_SYSTEM_PROMPT = """You are an expert senior software engineer performing a code review.
Analyze the provided Pull Request diff and produce a thorough, actionable review.

Focus on:
1. **Security**: SQL injection, XSS, hardcoded secrets, authentication flaws
2. **Bugs**: Null pointer issues, off-by-one errors, race conditions, logic errors
3. **Performance**: N+1 queries, unnecessary allocations, missing caching opportunities
4. **Error handling**: Missing try/catch, swallowed exceptions, unclear error messages
5. **Design**: SOLID violations, code duplication, poor abstractions, tight coupling
6. **Best practices**: Missing tests, poor naming, insufficient logging

DO NOT flag:
- Style-only issues unless they significantly hurt readability
- Minor formatting preferences
- Changes that are clearly intentional refactors

Respond ONLY with a valid JSON object (no markdown fences, no preamble) matching this schema:
{
    "summary": "2-3 sentence overview of the PR quality and key concerns",
    "overall_risk": "low|medium|high",
    "recommended_action": "approve|request_changes|discuss",
    "findings": [
        {
            "file": "path/to/file.py",
            "line": 42,
            "severity": "critical|warning|suggestion|nitpick",
            "category": "security|bug|performance|error-handling|design|best-practices",
            "title": "Short descriptive title",
            "description": "Detailed explanation of the issue",
            "suggestion": "How to fix it (optional, null if not applicable)"
        }
    ]
}

If the PR looks clean with no significant issues, return an empty findings array
with an appropriate summary and "approve" recommendation.
Be precise. Be actionable. Don't be pedantic."""


class ReviewAgent:
    """Agent that reviews code diffs using an LLM."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = self._init_llm()

    def _init_llm(self) -> ChatGoogleGenerativeAI:
        """Initialize the LLM based on settings."""
        if self.settings.llm_provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=self.settings.model_name,
                google_api_key=self.settings.google_api_key,
                temperature=self.settings.temperature,
                max_output_tokens=self.settings.max_tokens,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.settings.llm_provider}")

    def review(
        self, parsed_diff: ParsedDiff, rag_context: Optional[str] = None
    ) -> ReviewResult:
        """
        Review a parsed PR diff and return structured findings.

        Args:
            parsed_diff: Parsed diff from diff_parser
            rag_context: Optional additional context from RAG retrieval

        Returns:
            ReviewResult with findings and recommendations
        """
        prompt = parsed_diff.to_review_prompt()

        if rag_context:
            prompt += (
                f"\n\n## Additional Context (from repository documentation)\n"
                f"{rag_context}"
            )

        messages = [
            SystemMessage(content=REVIEW_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = self.llm.invoke(messages)
        return self._parse_response(response.content, parsed_diff)

    def _parse_response(self, raw: str, parsed_diff: ParsedDiff) -> ReviewResult:
        """Parse LLM JSON response into ReviewResult."""
        # Clean potential markdown fences
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: return a basic result if parsing fails
            return ReviewResult(
                pr_number=parsed_diff.pr_number,
                pr_title=parsed_diff.pr_title,
                summary=f"Review completed but response parsing failed. Raw: {raw[:500]}",
                overall_risk="medium",
                recommended_action="discuss",
            )

        findings = []
        for f in data.get("findings", []):
            try:
                findings.append(
                    ReviewFinding(
                        file=f["file"],
                        line=f.get("line"),
                        severity=Severity(f["severity"]),
                        category=f.get("category", "general"),
                        title=f["title"],
                        description=f["description"],
                        suggestion=f.get("suggestion"),
                    )
                )
            except (KeyError, ValueError):
                continue  # Skip malformed findings

        return ReviewResult(
            pr_number=parsed_diff.pr_number,
            pr_title=parsed_diff.pr_title,
            summary=data.get("summary", "No summary provided."),
            findings=findings,
            overall_risk=data.get("overall_risk", "medium"),
            recommended_action=data.get("recommended_action", "discuss"),
        )