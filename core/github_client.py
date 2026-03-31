from dataclasses import dataclass, field
from github import Github, GithubException
from typing import Optional


@dataclass
class PRFile:
    """Represents a single file changed in a PR."""

    filename: str
    status: str  # added, removed, modified, renamed
    additions: int
    deletions: int
    patch: Optional[str]  # The diff/patch content
    previous_filename: Optional[str] = None  # For renamed files


@dataclass
class PRData:
    """Structured representation of a Pull Request."""

    number: int
    title: str
    body: str
    author: str
    base_branch: str
    head_branch: str
    files: list[PRFile] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    total_additions: int = 0
    total_deletions: int = 0
    total_files_changed: int = 0

    @property
    def summary(self) -> str:
        return (
            f"PR #{self.number}: {self.title}\n"
            f"Author: {self.author}\n"
            f"Branch: {self.head_branch} → {self.base_branch}\n"
            f"Files changed: {self.total_files_changed} "
            f"(+{self.total_additions}, -{self.total_deletions})"
        )


class GitHubClient:
    """Client for interacting with GitHub's API to fetch PR data."""

    def __init__(self, token: str):
        self.github = Github(token)

    def get_pr(self, repo_name: str, pr_number: int) -> PRData:
        """
        Fetch a Pull Request and its file diffs.

        Args:
            repo_name: Repository in 'owner/repo' format
            pr_number: Pull request number

        Returns:
            PRData object with all PR information

        Raises:
            GithubException: If PR or repo not found
        """
        try:
            repo = self.github.get_repo(repo_name)
            pr = repo.get_pull(pr_number)
        except GithubException as e:
            raise ValueError(
                f"Failed to fetch PR #{pr_number} from {repo_name}: {e}"
            ) from e

        files = []
        for f in pr.get_files():
            files.append(
                PRFile(
                    filename=f.filename,
                    status=f.status,
                    additions=f.additions,
                    deletions=f.deletions,
                    patch=f.patch,
                    previous_filename=f.previous_filename,
                )
            )

        return PRData(
            number=pr.number,
            title=pr.title,
            body=pr.body or "",
            author=pr.user.login,
            base_branch=pr.base.ref,
            head_branch=pr.head.ref,
            files=files,
            labels=[label.name for label in pr.labels],
            total_additions=pr.additions,
            total_deletions=pr.deletions,
            total_files_changed=pr.changed_files,
        )

    def get_repo_files(
        self, repo_name: str, path: str = "", ref: str = "main"
    ) -> list[dict]:
        """
        List files in a repository directory (for RAG indexing).

        Args:
            repo_name: Repository in 'owner/repo' format
            path: Directory path within the repo
            ref: Branch or commit ref

        Returns:
            List of dicts with 'path', 'type', and 'content' keys
        """
        repo = self.github.get_repo(repo_name)
        contents = repo.get_contents(path, ref=ref)
        results = []

        while contents:
            item = contents.pop(0)
            if item.type == "dir":
                contents.extend(repo.get_contents(item.path, ref=ref))
            elif item.type == "file" and self._is_indexable(item.path):
                try:
                    decoded = item.decoded_content.decode("utf-8")
                    results.append(
                        {
                            "path": item.path,
                            "type": "file",
                            "content": decoded,
                        }
                    )
                except (UnicodeDecodeError, Exception):
                    continue  # Skip binary files

        return results

    @staticmethod
    def _is_indexable(path: str) -> bool:
        """Check if a file should be indexed for RAG."""
        indexable_extensions = {
            ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go",
            ".rs", ".md", ".txt", ".yml", ".yaml", ".toml", ".cfg",
            ".json", ".html", ".css", ".scss",
        }
        return any(path.endswith(ext) for ext in indexable_extensions)