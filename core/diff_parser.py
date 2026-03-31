import re
from dataclasses import dataclass, field
from typing import Optional
from core.github_client import PRFile, PRData


@dataclass
class DiffHunk:
    """A single hunk (change block) within a file diff."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str  # Function/class context if available
    added_lines: list[str] = field(default_factory=list)
    removed_lines: list[str] = field(default_factory=list)
    context_lines: list[str] = field(default_factory=list)


@dataclass
class ParsedFile:
    """Parsed representation of a single file's changes."""

    filename: str
    status: str
    language: str
    hunks: list[DiffHunk] = field(default_factory=list)
    additions: int = 0
    deletions: int = 0

    @property
    def is_test_file(self) -> bool:
        """Check if this is a test file."""
        test_patterns = ["test_", "_test.", ".test.", "tests/", "spec/", ".spec."]
        return any(p in self.filename.lower() for p in test_patterns)

    @property
    def is_config_file(self) -> bool:
        """Check if this is a configuration file."""
        config_extensions = {
            ".yml", ".yaml", ".toml", ".cfg", ".ini", ".env",
            ".json", ".lock",
        }
        config_names = {
            "Dockerfile", "Makefile", ".gitignore", ".dockerignore",
        }
        return (
            any(self.filename.endswith(ext) for ext in config_extensions)
            or self.filename.split("/")[-1] in config_names
        )

    @property
    def risk_score(self) -> float:
        """
        Heuristic risk score (0.0 - 1.0) based on file characteristics.
        Higher score = more attention needed during review.
        """
        score = 0.0

        # Large changes are riskier
        total_changes = self.additions + self.deletions
        if total_changes > 100:
            score += 0.3
        elif total_changes > 50:
            score += 0.2
        elif total_changes > 20:
            score += 0.1

        # Deletions are riskier than additions
        if self.deletions > self.additions:
            score += 0.15

        # Non-test source files are higher risk
        if not self.is_test_file and not self.is_config_file:
            score += 0.2

        # Certain paths indicate critical files
        critical_patterns = [
            "auth", "security", "payment", "migration", "schema",
            "middleware", "database", "model", "api/",
        ]
        if any(p in self.filename.lower() for p in critical_patterns):
            score += 0.25

        return min(score, 1.0)


@dataclass
class ParsedDiff:
    """Complete parsed diff for an entire PR."""

    pr_number: int
    pr_title: str
    pr_body: str
    files: list[ParsedFile] = field(default_factory=list)

    @property
    def high_risk_files(self) -> list[ParsedFile]:
        """Files with risk score above threshold."""
        return [f for f in self.files if f.risk_score >= 0.4]

    @property
    def total_changes(self) -> int:
        return sum(f.additions + f.deletions for f in self.files)

    def to_review_prompt(self) -> str:
        """
        Format parsed diff as a structured prompt for LLM review.
        Prioritizes high-risk files and includes context.
        """
        sections = []
        sections.append(f"## Pull Request: {self.pr_title}")
        sections.append(f"**Description:** {self.pr_body or 'No description provided.'}")
        sections.append(f"**Total files changed:** {len(self.files)}")
        sections.append(f"**Total changes:** {self.total_changes} lines\n")

        # Sort files by risk score descending
        sorted_files = sorted(self.files, key=lambda f: f.risk_score, reverse=True)

        for pf in sorted_files:
            risk_label = "HIGH" if pf.risk_score >= 0.4 else "MEDIUM" if pf.risk_score >= 0.2 else "LOW"
            sections.append(
                f"### File: {pf.filename} [{risk_label} RISK] "
                f"(+{pf.additions}, -{pf.deletions}) [{pf.language}]"
            )

            for i, hunk in enumerate(pf.hunks):
                sections.append(f"\n**Change block {i + 1}** (line {hunk.new_start}):")
                if hunk.header:
                    sections.append(f"Context: {hunk.header}")

                diff_lines = []
                for line in hunk.removed_lines:
                    diff_lines.append(f"- {line}")
                for line in hunk.added_lines:
                    diff_lines.append(f"+ {line}")

                sections.append("```diff")
                sections.append("\n".join(diff_lines))
                sections.append("```")

            sections.append("")  # Spacing between files

        return "\n".join(sections)


# --- Hunk header regex: @@ -old_start,old_count +new_start,new_count @@ optional_header
HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\s*(.*)"
)

# --- File extension to language mapping
LANG_MAP = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
    ".jsx": "React/JSX", ".tsx": "React/TSX", ".java": "Java",
    ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP",
    ".c": "C", ".cpp": "C++", ".cs": "C#", ".swift": "Swift",
    ".kt": "Kotlin", ".scala": "Scala", ".sh": "Shell",
    ".sql": "SQL", ".html": "HTML", ".css": "CSS",
    ".scss": "SCSS", ".yml": "YAML", ".yaml": "YAML",
    ".json": "JSON", ".toml": "TOML", ".md": "Markdown",
}


def detect_language(filename: str) -> str:
    """Detect programming language from file extension."""
    for ext, lang in LANG_MAP.items():
        if filename.endswith(ext):
            return lang
    return "Unknown"


def parse_patch(patch: Optional[str]) -> list[DiffHunk]:
    """
    Parse a unified diff patch string into structured hunks.

    Args:
        patch: Raw patch string from GitHub API

    Returns:
        List of DiffHunk objects
    """
    if not patch:
        return []

    hunks = []
    current_hunk = None

    for line in patch.split("\n"):
        match = HUNK_HEADER_RE.match(line)
        if match:
            if current_hunk:
                hunks.append(current_hunk)
            current_hunk = DiffHunk(
                old_start=int(match.group(1)),
                old_count=int(match.group(2) or 1),
                new_start=int(match.group(3)),
                new_count=int(match.group(4) or 1),
                header=match.group(5).strip(),
            )
        elif current_hunk is not None:
            if line.startswith("+"):
                current_hunk.added_lines.append(line[1:])
            elif line.startswith("-"):
                current_hunk.removed_lines.append(line[1:])
            else:
                current_hunk.context_lines.append(
                    line[1:] if line.startswith(" ") else line
                )

    if current_hunk:
        hunks.append(current_hunk)

    return hunks


def parse_pr(pr_data: PRData) -> ParsedDiff:
    """
    Parse an entire PR into a structured diff representation.

    Args:
        pr_data: PRData from GitHub client

    Returns:
        ParsedDiff with all files parsed
    """
    parsed_files = []

    for f in pr_data.files:
        hunks = parse_patch(f.patch)
        parsed_files.append(
            ParsedFile(
                filename=f.filename,
                status=f.status,
                language=detect_language(f.filename),
                hunks=hunks,
                additions=f.additions,
                deletions=f.deletions,
            )
        )

    return ParsedDiff(
        pr_number=pr_data.number,
        pr_title=pr_data.title,
        pr_body=pr_data.body,
        files=parsed_files,
    )