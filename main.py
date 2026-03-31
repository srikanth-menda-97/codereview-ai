import json
import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from config.settings import get_settings
from core.github_client import GitHubClient
from core.diff_parser import parse_pr
from agents.review_agent import ReviewAgent

console = Console()


@click.group()
def cli():
    """CodeReviewAI — Multi-Agent Code Review System."""
    pass


@cli.command()
@click.option("--repo", required=True, help="Repository in 'owner/repo' format")
@click.option("--pr", required=True, type=int, help="Pull request number")
@click.option("--use-rag", is_flag=True, default=False, help="Use RAG context")
@click.option("--output", type=click.Choice(["markdown", "json"]), default="markdown")
def review(repo: str, pr: int, use_rag: bool, output: str):
    """Review a GitHub Pull Request."""
    settings = get_settings()

    # Step 1: Fetch PR data
    console.print(f"\n[bold cyan]Fetching PR #{pr} from {repo}...[/]")
    github_client = GitHubClient(settings.github_token)

    try:
        pr_data = github_client.get_pr(repo, pr)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/]")
        raise SystemExit(1)

    console.print(Panel(pr_data.summary, title="PR Info", border_style="cyan"))

    # Step 2: Parse diffs
    console.print("[bold cyan]Parsing diffs...[/]")
    parsed_diff = parse_pr(pr_data)

    high_risk = parsed_diff.high_risk_files
    if high_risk:
        console.print(
            f"[yellow]Found {len(high_risk)} high-risk file(s):[/]"
        )
        for f in high_risk:
            console.print(f"  [yellow]• {f.filename} (risk: {f.risk_score:.2f})[/]")

    # Step 3: RAG context (placeholder for Week 3-4)
    rag_context = None
    if use_rag:
        console.print("[bold cyan]Retrieving RAG context...[/]")
        console.print("[dim]RAG not yet implemented — will be added in Week 3-4[/]")

    # Step 4: Run review
    console.print("[bold cyan]Running AI review...[/]")
    agent = ReviewAgent(settings)
    result = agent.review(parsed_diff, rag_context=rag_context)

    # Step 5: Output results
    if output == "json":
        console.print_json(json.dumps(result.to_dict(), indent=2))
    else:
        console.print(Markdown(result.to_markdown()))

    # Summary footer
    color = {"low": "green", "medium": "yellow", "high": "red"}[result.overall_risk]
    console.print(
        Panel(
            f"Risk: [{color}]{result.overall_risk.upper()}[/{color}] | "
            f"Action: {result.recommended_action.replace('_', ' ').title()} | "
            f"Findings: {len(result.findings)} "
            f"({result.critical_count} critical, {result.warning_count} warnings)",
            title="Review Complete",
            border_style=color,
        )
    )


@cli.command()
@click.option("--repo", required=True, help="Repository in 'owner/repo' format")
def index(repo: str):
    """Index repository documentation for RAG (Week 3-4)."""
    console.print(f"[bold cyan]Indexing {repo}...[/]")
    console.print("[dim]RAG indexing will be implemented in Week 3-4[/]")


@cli.command()
@click.option(
    "--dataset", required=True, type=click.Path(exists=True),
    help="Path to labeled PR dataset JSON",
)
def evaluate(dataset: str):
    """Run evaluation pipeline against labeled PRs (Week 5-6)."""
    console.print(f"[bold cyan]Evaluating against {dataset}...[/]")
    console.print("[dim]Evaluation pipeline will be implemented in Week 5-6[/]")


if __name__ == "__main__":
    cli()